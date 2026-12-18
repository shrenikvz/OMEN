'''
Graph metrics for posteriors over DAGs.

Every function takes adjacency matrices in the parent-in-column convention,
A[i, j] = 1 meaning j -> i, the convention of the benchmark scorer
(paper_results_reproduce/fair/score.py).

    * point metrics of one graph against the true DAG or CPDAG (SHD, TPR, F1,
      Brier score, AUROC);
    * ``dag_to_cpdag``, the completed partially directed graph of a DAG;
    * expected metrics over posterior samples, at the DAG and CPDAG level;
    * posterior entropy and coverage of the true graph.

Everything is NumPy; nothing here depends on a model.

Author: Shrenik Zinage
'''

import numpy as np


def _compute_auroc_from_flat(pred_flat, true_flat):
    """
    Internal helper to compute AUROC from flattened prediction and label arrays.
    
    Uses the Mann-Whitney U statistic formulation with proper tie handling.
    
    Args:
        pred_flat: Flattened predicted probabilities
        true_flat: Flattened binary labels
    
    Returns:
        auroc: AUROC score, or NaN if only one class is present.
    """
    pred_flat = np.asarray(pred_flat, dtype=np.float64)
    true_flat = np.asarray(true_flat, dtype=np.int32)
    
    n_pos = np.sum(true_flat == 1)
    n_neg = np.sum(true_flat == 0)
    
    # AUROC is undefined when only one class is present
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    
    # Sort predictions and corresponding labels
    order = np.argsort(pred_flat)
    pred_sorted = pred_flat[order]
    true_sorted = true_flat[order]
    
    # Compute ranks with tie handling (average ranks for tied values)
    n = len(pred_flat)
    ranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        # Find all elements with the same predicted value (ties)
        while j < n and pred_sorted[j] == pred_sorted[i]:
            j += 1
        # Assign average rank to all tied elements (1-indexed)
        avg_rank = (i + 1 + j) / 2.0
        ranks[i:j] = avg_rank
        i = j
    
    # Sum of ranks for positive examples
    sum_ranks_pos = np.sum(ranks[true_sorted == 1])
    
    # Mann-Whitney U statistic formula for AUROC
    # U = R - n_pos*(n_pos+1)/2, where R is sum of positive ranks
    # AUROC = U / (n_pos * n_neg)
    auroc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    
    return float(auroc)


def compute_metrics(pred_adj, true_adj, pred_probs=None):
    """
    Computes comprehensive DAG learning metrics.
    
    Computes both binary classification metrics (SHD, TPR, F1) and, if soft
    predictions are provided, probabilistic metrics (Brier Score, AUROC).
    
    Args:
        pred_adj: Predicted binary adjacency matrix [m, m]
        true_adj: Ground truth binary adjacency matrix [m, m]
        pred_probs: Optional predicted edge probabilities (soft adjacency) [m, m].
                    Values should be in [0, 1]. Required for Brier Score and AUROC.

    Returns:
        dict with keys:
            - 'SHD': Structural Hamming Distance (lower is better, 0 = perfect)
            - 'TPR': True Positive Rate (higher is better, 1 = all true edges found)
            - 'F1': F1 Score (higher is better, 1 = perfect)
            - 'Brier': Brier Score (lower is better, 0 = perfect). None if pred_probs not provided.
            - 'AUROC': Area Under ROC Curve (higher is better, 1 = perfect). None if pred_probs not provided.
    """
    # Compute TP, FP, FN for binary metrics
    TP = np.sum((pred_adj == 1) & (true_adj == 1))
    FP = np.sum((pred_adj == 1) & (true_adj == 0))
    FN = np.sum((pred_adj == 0) & (true_adj == 1))
    
    # SHD: Structural Hamming Distance
    SHD = int(FP + FN)
    
    # TPR: True Positive Rate (Recall)
    n_true_edges = np.sum(true_adj == 1)
    TPR = float(TP / n_true_edges) if n_true_edges > 0 else 1.0
    
    # F1 Score: Harmonic mean of precision and recall
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    if precision + recall == 0:
        F1 = 0.0
    else:
        F1 = float(2.0 * (precision * recall) / (precision + recall))
    
    # Probabilistic metrics (require soft predictions)
    Brier = None
    AUROC = None
    
    if pred_probs is not None:
        m = pred_probs.shape[0]
        # Off-diagonal mask to exclude self-loops
        mask = np.ones((m, m), dtype=np.float32) - np.eye(m, dtype=np.float32)
        
        pred_flat = pred_probs[mask == 1].astype(np.float64)
        true_flat = true_adj[mask == 1].astype(np.float64)
        
        # Brier Score: Mean squared error between probabilities and binary labels
        Brier = float(np.mean((pred_flat - true_flat) ** 2))
        
        # AUROC: Area Under ROC Curve
        AUROC = _compute_auroc_from_flat(pred_flat, true_flat.astype(np.int32))
    
    return {
        'SHD': SHD,
        'TPR': TPR,
        'F1': F1,
        'Brier': Brier,
        'AUROC': AUROC
    }


def dag_to_cpdag(dag_adj):
    """
    Converts a DAG to its Markov Equivalence Class representation (CPDAG/Essential Graph).
    
    A CPDAG has directed edges where all DAGs in the MEC agree, and undirected edges
    where orientation varies across equivalent DAGs. Uses v-structure detection 
    followed by Meek's orientation rules.
    
    Args:
        dag_adj: (m, m) numpy array where dag_adj[i, j] = 1 means i -> j.
        
    Returns:
        cpdag_adj: (m, m) numpy array.
                   1 at [i, j] and 0 at [j, i] => i -> j (Directed, compelled)
                   1 at [i, j] and 1 at [j, i] => i - j (Undirected, reversible)
    """
    m = dag_adj.shape[0]
    # Step 1: Extract skeleton (edge existence ignoring direction)
    skeleton = ((dag_adj + dag_adj.T) > 0).astype(int)
    # Initialize CPDAG with all edges undirected (symmetric 1s)
    cpdag = skeleton.copy()
    
    # Step 2: Identify and orient v-structures (immoralities)
    # V-structure: i -> k <- j where i and j are NOT adjacent
    # These orientations are compelled (identical across MEC)
    for k in range(m):
        parents = np.where(dag_adj[:, k] == 1)[0]
        if len(parents) < 2:
            continue
        
        # Check all pairs of parents for v-structure
        for idx1 in range(len(parents)):
            for idx2 in range(idx1 + 1, len(parents)):
                i = parents[idx1]
                j = parents[idx2]
                
                # V-structure requires non-adjacency between parents
                if skeleton[i, j] == 0:
                    # Orient both edges into k (compelled by v-structure)
                    cpdag[i, k] = 1
                    cpdag[k, i] = 0
                    cpdag[j, k] = 1
                    cpdag[k, j] = 0
    
    # Step 3: Apply Meek's rules iteratively until convergence
    # These rules propagate orientations to avoid creating new v-structures or cycles
    while True:
        changed = False
        
        # Rule 1: i -> k - j and i ⊥ j => orient k -> j
        # Prevents creating new v-structure i -> k <- j
        directed_edges = np.argwhere((cpdag == 1) & (cpdag.T == 0))
        for i, k in directed_edges:
            # Find undirected neighbors of k
            neighbors_k = np.where((cpdag[k, :] == 1) & (cpdag[:, k] == 1))[0]
            for j in neighbors_k:
                if skeleton[i, j] == 0:  # i and j non-adjacent
                    cpdag[k, j] = 1
                    cpdag[j, k] = 0
                    changed = True
        
        # Rule 2: i -> k -> j and i - j => orient i -> j
        # Prevents creating cycle i -> k -> j -> i
        for k in range(m):
            parents_k = np.where((cpdag[:, k] == 1) & (cpdag[k, :] == 0))[0]
            children_k = np.where((cpdag[k, :] == 1) & (cpdag[:, k] == 0))[0]
            
            for i in parents_k:
                for j in children_k:
                    if cpdag[i, j] == 1 and cpdag[j, i] == 1:  # i - j undirected
                        cpdag[i, j] = 1
                        cpdag[j, i] = 0
                        changed = True
                        
        # Rule 3: i - k -> j, i - l -> j, k ⊥ l, i - j => orient i -> j
        # Two non-adjacent paths force orientation
        undirected_edges = np.argwhere(np.triu((cpdag == 1) & (cpdag.T == 1)))
        for idx in range(len(undirected_edges)):
            i, j = undirected_edges[idx]
            
            # Track whether this specific edge was oriented (not the global flag)
            edge_oriented = False
            
            # Find neighbors of i that have directed edge to j
            neighbors_i = np.where((cpdag[i, :] == 1) & (cpdag[:, i] == 1))[0]
            candidates = []
            for node in neighbors_i:
                if node == j: continue
                if cpdag[node, j] == 1 and cpdag[j, node] == 0:
                    candidates.append(node)
            
            # Need two non-adjacent candidates
            if len(candidates) >= 2:
                found_pair = False
                for c1_idx in range(len(candidates)):
                    for c2_idx in range(c1_idx + 1, len(candidates)):
                        k = candidates[c1_idx]
                        l = candidates[c2_idx]
                        if skeleton[k, l] == 0:
                            cpdag[i, j] = 1
                            cpdag[j, i] = 0
                            changed = True
                            edge_oriented = True
                            found_pair = True
                            break
                    if found_pair: break
            
            # Symmetric check: maybe j -> i is the correct orientation
            # Use per-edge flag so other rules' changes don't skip this check
            if not edge_oriented:
                neighbors_j = np.where((cpdag[j, :] == 1) & (cpdag[:, j] == 1))[0]
                candidates_j = []
                for node in neighbors_j:
                    if node == i: continue
                    if cpdag[node, i] == 1 and cpdag[i, node] == 0:
                        candidates_j.append(node)
                
                if len(candidates_j) >= 2:
                    found_pair = False
                    for c1_idx in range(len(candidates_j)):
                        for c2_idx in range(c1_idx + 1, len(candidates_j)):
                            k = candidates_j[c1_idx]
                            l = candidates_j[c2_idx]
                            if skeleton[k, l] == 0:
                                cpdag[j, i] = 1
                                cpdag[i, j] = 0
                                changed = True
                                found_pair = True
                                break
                        if found_pair: break

        if not changed:
            break
            
    return cpdag


def compute_shd_cpdag(pred_cpdag, true_cpdag):
    """
    Compute Structural Hamming Distance between two CPDAGs.
    
    SHD for CPDAGs counts: (1) missing/extra edges in skeleton, 
    (2) orientation mismatches on common edges.
    
    Convention: 
      A[i,j]=1, A[j,i]=0 => directed i->j
      A[i,j]=1, A[j,i]=1 => undirected i-j
    """
    # Extract skeletons (ignore orientation)
    pred_skel = ((pred_cpdag + pred_cpdag.T) > 0).astype(int)
    true_skel = ((true_cpdag + true_cpdag.T) > 0).astype(int)
    
    # Skeleton errors: divide by 2 since symmetric matrices double-count edges
    diff_skel = np.abs(pred_skel - true_skel)
    skeleton_errors = np.sum(diff_skel) / 2
    
    # Orientation errors on edges present in both graphs
    intersection = (pred_skel * true_skel)
    orientation_errors = 0
    m = pred_cpdag.shape[0]
    
    # Only check upper triangle to avoid double-counting
    for i in range(m):
        for j in range(i+1, m):
            if intersection[i, j] == 1:
                # Encode orientation: 0=undirected, 1=i->j, 2=j->i
                pred_dir = 0
                if pred_cpdag[i,j]==1 and pred_cpdag[j,i]==1: pred_dir = 0
                elif pred_cpdag[i,j]==1: pred_dir = 1
                elif pred_cpdag[j,i]==1: pred_dir = 2
                
                true_dir = 0
                if true_cpdag[i,j]==1 and true_cpdag[j,i]==1: true_dir = 0
                elif true_cpdag[i,j]==1: true_dir = 1
                elif true_cpdag[j,i]==1: true_dir = 2
                
                if pred_dir != true_dir:
                    orientation_errors += 1
                    
    return skeleton_errors + orientation_errors


def compute_tpr_cpdag(pred_cpdag, true_cpdag):
    """
    Compute skeleton-level True Positive Rate (adjacency recall) for CPDAGs.
    An edge is a TP if it exists in both skeletons, regardless of orientation.
    
    Returns:
        TPR = (# edges in both) / (# edges in true graph)
    """
    pred_skel = ((pred_cpdag + pred_cpdag.T) > 0).astype(int)
    true_skel = ((true_cpdag + true_cpdag.T) > 0).astype(int)
    
    # Divide by 2 since symmetric matrices count each edge twice
    TP = np.sum((pred_skel == 1) & (true_skel == 1)) / 2
    P = np.sum(true_skel) / 2
    
    # Handle edge case of empty true graph
    if P == 0:
        return 1.0 if np.sum(pred_skel) == 0 else 0.0
        
    return TP / P


def compute_f1_cpdag(pred_cpdag, true_cpdag):
    """
    Compute skeleton-level F1 Score for CPDAGs.
    
    F1 is the harmonic mean of precision and recall, computed on the skeleton
    (ignoring edge orientations). An edge is a TP if it exists in both skeletons.
    
    Args:
        pred_cpdag: Predicted CPDAG adjacency matrix [m, m]
        true_cpdag: Ground truth CPDAG adjacency matrix [m, m]
    
    Returns:
        F1 score in [0, 1]. Higher is better (1 = perfect skeleton recovery).
    """
    # Extract skeletons (symmetric adjacency, ignoring orientation)
    pred_skel = ((pred_cpdag + pred_cpdag.T) > 0).astype(int)
    true_skel = ((true_cpdag + true_cpdag.T) > 0).astype(int)
    
    # Use upper triangle to count edges (avoid double-counting)
    pred_upper = np.triu(pred_skel, k=1)
    true_upper = np.triu(true_skel, k=1)
    
    TP = np.sum((pred_upper == 1) & (true_upper == 1))
    FP = np.sum((pred_upper == 1) & (true_upper == 0))
    FN = np.sum((pred_upper == 0) & (true_upper == 1))
    
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2.0 * (precision * recall) / (precision + recall)
    return float(f1)


def compute_brier_cpdag(pred_probs, true_cpdag):
    """
    Compute skeleton-level Brier Score for CPDAGs.
    
    Measures calibration quality at the skeleton level: mean squared error between
    predicted edge probabilities and true skeleton edges. For CPDAGs, we symmetrize
    both predictions (max of both directions) and true skeleton, then compute
    Brier score on the upper triangle.
    
    Args:
        pred_probs: Predicted edge probabilities (soft adjacency) [m, m].
                    Values should be in [0, 1].
        true_cpdag: Ground truth CPDAG adjacency matrix [m, m]
    
    Returns:
        Brier score in [0, 1]. Lower is better (0 = perfect calibration).
    """
    m = pred_probs.shape[0]
    
    # Symmetrize predictions: take max of both directions for skeleton probability
    pred_skel_probs = np.maximum(pred_probs, pred_probs.T)
    
    # Extract true skeleton (binary)
    true_skel = ((true_cpdag + true_cpdag.T) > 0).astype(np.float64)
    
    # Upper triangle mask (exclude diagonal and lower triangle)
    upper_mask = np.triu(np.ones((m, m), dtype=np.float32), k=1)
    
    pred_flat = pred_skel_probs[upper_mask == 1].astype(np.float64)
    true_flat = true_skel[upper_mask == 1].astype(np.float64)
    
    # Brier score = mean squared error
    brier = np.mean((pred_flat - true_flat) ** 2)
    return float(brier)


def compute_auroc_cpdag(pred_probs, true_cpdag):
    """
    Compute skeleton-level AUROC for CPDAGs.
    
    Measures ranking quality at the skeleton level: probability that a randomly
    chosen true skeleton edge has a higher predicted probability than a randomly
    chosen non-edge. Predictions are symmetrized (max of both directions).
    
    Args:
        pred_probs: Predicted edge probabilities (soft adjacency) [m, m].
                    Values should be in [0, 1].
        true_cpdag: Ground truth CPDAG adjacency matrix [m, m]
    
    Returns:
        AUROC score in [0, 1]. Higher is better (1 = perfect ranking,
        0.5 = random). Returns NaN if only one class is present.
    """
    m = pred_probs.shape[0]
    
    # Symmetrize predictions: take max of both directions for skeleton probability
    pred_skel_probs = np.maximum(pred_probs, pred_probs.T)
    
    # Extract true skeleton (binary)
    true_skel = ((true_cpdag + true_cpdag.T) > 0).astype(np.int32)
    
    # Upper triangle mask (exclude diagonal and lower triangle)
    upper_mask = np.triu(np.ones((m, m), dtype=np.float32), k=1)
    
    pred_flat = pred_skel_probs[upper_mask == 1].astype(np.float64)
    true_flat = true_skel[upper_mask == 1].astype(np.int32)
    
    return _compute_auroc_from_flat(pred_flat, true_flat)


def compute_metrics_cpdag(pred_cpdag, true_cpdag, pred_probs=None):
    """
    Computes comprehensive CPDAG (skeleton-level) metrics.
    
    Computes both binary classification metrics (SHD, TPR, F1) on the skeleton
    and, if soft predictions are provided, probabilistic metrics (Brier Score, AUROC).
    
    Args:
        pred_cpdag: Predicted CPDAG adjacency matrix [m, m]
        true_cpdag: Ground truth CPDAG adjacency matrix [m, m]
        pred_probs: Optional predicted edge probabilities (soft adjacency) [m, m].
                    Values should be in [0, 1]. Required for Brier Score and AUROC.

    Returns:
        dict with keys:
            - 'SHD': Structural Hamming Distance for CPDAGs (lower is better)
            - 'TPR': Skeleton-level True Positive Rate (higher is better)
            - 'F1': Skeleton-level F1 Score (higher is better)
            - 'Brier': Skeleton-level Brier Score (lower is better). None if pred_probs not provided.
            - 'AUROC': Skeleton-level AUROC (higher is better). None if pred_probs not provided.
    """
    SHD = compute_shd_cpdag(pred_cpdag, true_cpdag)
    TPR = compute_tpr_cpdag(pred_cpdag, true_cpdag)
    F1 = compute_f1_cpdag(pred_cpdag, true_cpdag)
    
    Brier = None
    AUROC = None
    
    if pred_probs is not None:
        Brier = compute_brier_cpdag(pred_probs, true_cpdag)
        AUROC = compute_auroc_cpdag(pred_probs, true_cpdag)
    
    return {
        'SHD': SHD,
        'TPR': TPR,
        'F1': F1,
        'Brier': Brier,
        'AUROC': AUROC
    }


def compute_expected_metrics(A_samples_binary, true_adj, pred_probs=None):
    """
    Computes expected DAG metrics by averaging over posterior samples.
    
    For each binary adjacency sample, computes SHD, TPR, and F1 against the
    ground truth, then averages to get expected values under the posterior.
    AUROC and Brier Score are computed on the soft predictions (posterior mean).
    
    Args:
        A_samples_binary: Array of binary adjacency samples [S, m, m]
        true_adj: Ground truth binary adjacency matrix [m, m]
        pred_probs: Optional posterior mean (soft adjacency) [m, m] for AUROC/Brier.
    
    Returns:
        dict with keys:
            - 'E_SHD': Expected Structural Hamming Distance
            - 'E_TPR': Expected True Positive Rate
            - 'E_F1': Expected F1 Score
            - 'Brier': Brier Score (on pred_probs). None if pred_probs not provided.
            - 'AUROC': AUROC (on pred_probs). None if pred_probs not provided.
    """
    num_samples = A_samples_binary.shape[0]
    true_adj = true_adj.astype(int)
    
    shd_list = []
    tpr_list = []
    f1_list = []
    
    n_true_edges = np.sum(true_adj == 1)
    
    for i in range(num_samples):
        pred_adj = A_samples_binary[i].astype(int)
        
        # Compute TP, FP, FN
        TP = np.sum((pred_adj == 1) & (true_adj == 1))
        FP = np.sum((pred_adj == 1) & (true_adj == 0))
        FN = np.sum((pred_adj == 0) & (true_adj == 1))
        
        # SHD
        shd = int(FP + FN)
        shd_list.append(shd)
        
        # TPR
        tpr = float(TP / n_true_edges) if n_true_edges > 0 else 1.0
        tpr_list.append(tpr)
        
        # F1
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * (precision * recall) / (precision + recall)
        f1_list.append(f1)
    
    # Compute expected values
    E_SHD = float(np.mean(shd_list))
    E_TPR = float(np.mean(tpr_list))
    E_F1 = float(np.mean(f1_list))
    
    # Probabilistic metrics on soft predictions
    Brier = None
    AUROC = None
    
    if pred_probs is not None:
        m = pred_probs.shape[0]
        mask = np.ones((m, m), dtype=np.float32) - np.eye(m, dtype=np.float32)
        
        pred_flat = pred_probs[mask == 1].astype(np.float64)
        true_flat = true_adj[mask == 1].astype(np.float64)
        
        Brier = float(np.mean((pred_flat - true_flat) ** 2))
        AUROC = _compute_auroc_from_flat(pred_flat, true_flat.astype(np.int32))
    
    return {
        'E_SHD': E_SHD,
        'E_TPR': E_TPR,
        'E_F1': E_F1,
        'Brier': Brier,
        'AUROC': AUROC
    }


def _get_unique_dags_and_probs(A_samples_binary):
    """
    Helper to extract unique DAGs and their empirical probabilities from samples.
    """
    num_samples = A_samples_binary.shape[0]
    unique_counts = {}
    
    for i in range(num_samples):
        # Use bytes as hashable key
        key = A_samples_binary[i].tobytes()
        unique_counts[key] = unique_counts.get(key, 0) + 1
        
    unique_dags = []
    probs = []
    
    m = A_samples_binary.shape[1]
    
    for key, count in unique_counts.items():
        dag = np.frombuffer(key, dtype=A_samples_binary.dtype).reshape(m, m)
        unique_dags.append(dag)
        probs.append(count / num_samples)
        
    return unique_dags, np.array(probs)


def compute_posterior_entropy(A_samples_binary):
    """
    Computes the entropy of the posterior distribution over DAGs.
    H(P) = - sum(p * log(p))
    
    Higher entropy indicates higher uncertainty (posterior is more spread out).
    Lower entropy indicates the model is more confident (concentrated on fewer DAGs).
    
    Args:
        A_samples_binary: Array of binary adjacency samples [S, m, m]
        
    Returns:
        Entropy value (float)
    """
    _, probs = _get_unique_dags_and_probs(A_samples_binary)
    # Add epsilon to avoid log(0)
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    return float(entropy)


def compute_coverage_probability(A_samples_binary, true_adj, k_list=[1, 5, 10]):
    """
    Computes whether the true DAG is within the top-K most probable DAGs (Credible Set).
    
    Args:
        A_samples_binary: Array of binary adjacency samples [S, m, m]
        true_adj: Ground truth binary adjacency matrix [m, m]
        k_list: List of K values to check (e.g., is true DAG in top-1, top-5, top-10?)
        
    Returns:
        dict: {f'top_{k}': 1.0 if true DAG in top-K else 0.0}
        prob_true: Posterior probability of the true DAG
    """
    unique_dags, probs = _get_unique_dags_and_probs(A_samples_binary)
    
    # Sort by probability descending
    sorted_indices = np.argsort(-probs)
    sorted_dags = [unique_dags[i] for i in sorted_indices]
    sorted_probs = probs[sorted_indices]
    
    true_adj = true_adj.astype(A_samples_binary.dtype)
    true_in_top_k = {}
    
    # Find rank of true DAG
    true_rank = -1
    prob_true = 0.0
    
    for i, dag in enumerate(sorted_dags):
        if np.array_equal(dag, true_adj):
            true_rank = i + 1
            prob_true = sorted_probs[i]
            break
            
    for k in k_list:
        # If true DAG was found and its rank is <= k
        if true_rank != -1 and true_rank <= k:
            true_in_top_k[f'top_{k}'] = 1.0
        else:
            true_in_top_k[f'top_{k}'] = 0.0
            
    return true_in_top_k, float(prob_true)


def compute_expected_metrics_cpdag(A_samples_binary, true_cpdag, pred_probs=None):
    """
    Computes expected CPDAG (skeleton-level) metrics by averaging over posterior samples.
    
    For each binary adjacency sample, converts to CPDAG, then computes SHD, TPR, 
    and F1 against the ground truth CPDAG, then averages to get expected values.
    AUROC and Brier Score are computed on the soft predictions (posterior mean).
    
    Args:
        A_samples_binary: Array of binary adjacency samples [S, m, m]
        true_cpdag: Ground truth CPDAG adjacency matrix [m, m]
        pred_probs: Optional posterior mean (soft adjacency) [m, m] for AUROC/Brier.
    
    Returns:
        dict with keys:
            - 'E_SHD': Expected CPDAG Structural Hamming Distance
            - 'E_TPR': Expected CPDAG TPR (skeleton recall)
            - 'E_F1': Expected CPDAG F1 Score (skeleton F1)
            - 'Brier': CPDAG Brier Score (on pred_probs). None if pred_probs not provided.
            - 'AUROC': CPDAG AUROC (on pred_probs). None if pred_probs not provided.
    """
    num_samples = A_samples_binary.shape[0]
    
    shd_list = []
    tpr_list = []
    f1_list = []
    
    for i in range(num_samples):
        pred_adj = A_samples_binary[i].astype(int)
        # Convert DAG to CPDAG
        # Convention: our adjacency is j→i, dag_to_cpdag expects i→j
        pred_cpdag = dag_to_cpdag(pred_adj.T).T
        
        # Compute CPDAG metrics
        shd = compute_shd_cpdag(pred_cpdag, true_cpdag)
        tpr = compute_tpr_cpdag(pred_cpdag, true_cpdag)
        f1 = compute_f1_cpdag(pred_cpdag, true_cpdag)
        
        shd_list.append(shd)
        tpr_list.append(tpr)
        f1_list.append(f1)
    
    # Compute expected values
    E_SHD = float(np.mean(shd_list))
    E_TPR = float(np.mean(tpr_list))
    E_F1 = float(np.mean(f1_list))
    
    # Probabilistic metrics on soft predictions (CPDAG level)
    Brier = None
    AUROC = None
    
    if pred_probs is not None:
        Brier = compute_brier_cpdag(pred_probs, true_cpdag)
        AUROC = compute_auroc_cpdag(pred_probs, true_cpdag)
    
    return {
        'E_SHD': E_SHD,
        'E_TPR': E_TPR,
        'E_F1': E_F1,
        'Brier': Brier,
        'AUROC': AUROC
    }


def _get_unique_cpdags_and_probs(A_samples_binary):
    """
    Helper to extract unique CPDAGs and their empirical probabilities from DAG samples.
    First converts each DAG sample to its CPDAG, then counts uniques.
    """
    num_samples = A_samples_binary.shape[0]
    unique_counts = {}
    
    for i in range(num_samples):
        # Convert DAG -> CPDAG
        # Convention: A_samples_binary is j->i, dag_to_cpdag expects i->j
        # So we transpose before and after
        dag = A_samples_binary[i].astype(int)
        cpdag = dag_to_cpdag(dag.T).T
        cpdag = cpdag.astype(np.int8)
        
        # Use bytes as hashable key
        key = cpdag.tobytes()
        unique_counts[key] = unique_counts.get(key, 0) + 1
        
    unique_cpdags = []
    probs = []
    
    m = A_samples_binary.shape[1]
    
    for key, count in unique_counts.items():
        cpdag = np.frombuffer(key, dtype=np.int8).reshape(m, m)
        unique_cpdags.append(cpdag)
        probs.append(count / num_samples)
        
    return unique_cpdags, np.array(probs)


def compute_posterior_entropy_cpdag(A_samples_binary):
    """
    Computes the entropy of the posterior distribution over Markov Equivalence Classes (CPDAGs).
    
    1. Converts all sampled DAGs to CPDAGs.
    2. Computes empirical distribution over unique CPDAGs.
    3. Calculates entropy H(P_cpdag).
    
    This is often more meaningful than DAG entropy because uncertainty within an MEC 
    is expected/unavoidable, while uncertainty across MECs represents true structural ambiguity.
    
    Args:
        A_samples_binary: Array of binary adjacency samples [S, m, m]
        
    Returns:
        Entropy value (float)
    """
    _, probs = _get_unique_cpdags_and_probs(A_samples_binary)
    # Add epsilon to avoid log(0)
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    return float(entropy)


def compute_coverage_probability_cpdag(A_samples_binary, true_cpdag, k_list=[1, 5, 10]):
    """
    Computes whether the true CPDAG is within the top-K most probable MECs (Credible Set).
    
    Args:
        A_samples_binary: Array of binary adjacency samples [S, m, m]
        true_cpdag: Ground truth CPDAG adjacency matrix [m, m]
        k_list: List of K values to check
        
    Returns:
        dict: {f'top_{k}': 1.0 if true CPDAG in top-K else 0.0}
        prob_true: Posterior probability of the true CPDAG
    """
    unique_cpdags, probs = _get_unique_cpdags_and_probs(A_samples_binary)
    
    # Sort by probability descending
    sorted_indices = np.argsort(-probs)
    sorted_cpdags = [unique_cpdags[i] for i in sorted_indices]
    sorted_probs = probs[sorted_indices]
    
    true_cpdag = true_cpdag.astype(np.int8)
    true_in_top_k = {}
    
    # Find rank of true CPDAG
    true_rank = -1
    prob_true = 0.0
    
    for i, cpdag in enumerate(sorted_cpdags):
        if np.array_equal(cpdag, true_cpdag):
            true_rank = i + 1
            prob_true = sorted_probs[i]
            break
            
    for k in k_list:
        if true_rank != -1 and true_rank <= k:
            true_in_top_k[f'top_{k}'] = 1.0
        else:
            true_in_top_k[f'top_{k}'] = 0.0
            
    return true_in_top_k, float(prob_true)
