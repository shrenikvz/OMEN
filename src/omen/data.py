'''
Data module for OMEN: batch loader for the shared HDF5 corpus.

Per batch, a sample size N_b ~ U{n_min, ..., n_max - 1} is drawn (the rule of
BCNP's ``transformer_classifier_split_withpadding``, numpy randint), rows are
subsampled without replacement, each dataset is standardized, and the batch
is padded to the smallest bucket >= N_b so that the jitted step compiles once
per bucket.  Padded rows sit at the end and are excluded through n_valid.

Author: Shrenik Zinage
'''

import queue
import threading
from pathlib import Path

import numpy as np

# =============================================================================
# Padding and Standardization
# =============================================================================
# Sample-axis buckets are 2^k - 1 so that, with the query token, the attention
# length is a multiple of 64 (a requirement of the cuDNN flash-attention path).
BUCKETS = (63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383)


def bucket(n):
    """Returns the smallest bucket >= n, or n itself above the largest bucket."""
    for size in BUCKETS:
        if n <= size:
            return size
    return n


def standardize(X):
    """
    Standardizes every column to zero mean and unit (population) variance.

    The epsilon keeps a constant column finite: it becomes all zeros.  The
    released models were trained on data standardized by exactly this rule.

    Args:
        X: Data [n, d]

    Returns:
        Standardized data [n, d]
    """
    return (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-8)


def pad_batch(Xs, d_max=None):
    """
    Pads a list of datasets into one array.

    Rows are padded at the end up to the bucket of the longest dataset, and
    columns up to the widest dataset (or ``d_max``).

    Args:
        Xs: List of B datasets, each [n_i, d_i]
        d_max: Padded number of columns; None uses the widest dataset

    Returns:
        x: Padded data [B, Nb, Dmax] float32
        n_valid: Number of valid rows per dataset [B] int32
        d_valid: Number of valid columns per dataset [B] int32
    """
    num_rows = bucket(max(x.shape[0] for x in Xs))
    D = d_max or max(x.shape[1] for x in Xs)
    out = np.zeros((len(Xs), num_rows, D), np.float32)
    for k, x in enumerate(Xs):
        out[k, : x.shape[0], : x.shape[1]] = x
    n_valid = np.array([x.shape[0] for x in Xs], np.int32)
    d_valid = np.array([x.shape[1] for x in Xs], np.int32)
    return out, n_valid, d_valid


# =============================================================================
# HDF5 Corpus
# =============================================================================

class Corpus:
    """
    Read-only view of one split of a corpus written by ``omen.corpus``.

    The split directory holds equal-sized shards ``shard_NNNN.hdf5`` with the
    datasets ``data`` [S, N, D], ``label`` [S, D, D] (i -> j) and ``order``
    [S, D].  Datasets are addressed by one global index across shards.
    """

    def __init__(self, split_dir):
        # h5py is needed only to read training corpora, so sampling from a
        # trained model (omen.infer, omen.pretrained) does not require it.
        import h5py

        self.files = sorted(Path(split_dir).glob("shard_*.hdf5"))
        if not self.files:
            raise FileNotFoundError(f"No shards in {split_dir}.")
        self.handles = [h5py.File(f, "r") for f in self.files]
        self.sizes = [handle["data"].shape[0] for handle in self.handles]
        self.total = sum(self.sizes)

    def get(self, idx):
        """
        Reads one dataset.

        Args:
            idx: Global index in [0, total)

        Returns:
            data: Observations [N, D] float32
            label: Adjacency, label[i, j] = 1 means i -> j [D, D] int8
            order: Latent topological order of the simulator [D] int32
        """
        shard, row = 0, idx
        while row >= self.sizes[shard]:
            row -= self.sizes[shard]
            shard += 1
        handle = self.handles[shard]
        return (
            handle["data"][row],
            handle["label"][row].astype(np.int8),
            handle["order"][row].astype(np.int32),
        )


# =============================================================================
# Training Batch Stream
# =============================================================================

class BatchStream:
    """
    Infinite shuffled stream of padded batches, prefetched on a thread.

    NOTE: the batch contents are a deterministic function of ``seed`` through
    the order of the calls on ``self.rng`` (one permutation per epoch, one
    sample size per batch, one row subsample per dataset).  Do not reorder
    them.
    """

    def __init__(self, split_dir, batch_size, n_min, n_max, seed, prefetch=8,
                 standardize_data=True):
        """
        Args:
            split_dir: Directory of the split (``<corpus>/train``)
            batch_size: Number of datasets per batch B
            n_min, n_max: Range of the per-batch sample size (n_max exclusive)
            seed: Seed of the NumPy generator that drives the stream
            prefetch: Number of batches kept ready in the queue
            standardize_data: Standardize every subsampled dataset
        """
        self.c = Corpus(split_dir)
        self.std = standardize_data
        self.B, self.n_min, self.n_max = batch_size, n_min, n_max
        self.rng = np.random.default_rng(seed)
        self.q = queue.Queue(maxsize=prefetch)
        self.t = threading.Thread(target=self._worker, daemon=True)
        self.t.start()

    def make(self, idxs, n):
        """
        Builds one batch.

        Args:
            idxs: Global dataset indices of the batch [B]
            n: Number of rows to subsample from every dataset

        Returns:
            Dict with ``x`` [B, Nb, D] float32, ``n_valid`` [B], ``d_valid``
            [B], ``graph`` [B, D, D] bool (i -> j) and ``order`` [B, D]
        """
        Xs, Gs, Os = [], [], []
        for i in idxs:
            X, G, O = self.c.get(int(i))
            rows = self.rng.choice(X.shape[0], size=min(n, X.shape[0]), replace=False)
            Xs.append(standardize(X[rows]) if self.std else X[rows])
            Gs.append(G)
            Os.append(O)
        x, n_valid, d_valid = pad_batch(Xs)
        return dict(x=x, n_valid=n_valid, d_valid=d_valid,
                    graph=np.stack(Gs).astype(bool), order=np.stack(Os))

    def _worker(self):
        """Fills the queue forever: one pass over a fresh permutation per epoch."""
        while True:
            perm = self.rng.permutation(self.c.total)
            for start in range(0, len(perm) - self.B + 1, self.B):
                n = int(self.rng.integers(self.n_min, self.n_max))
                self.q.put(self.make(perm[start:start + self.B], n))

    def __iter__(self):
        while True:
            yield self.q.get()
