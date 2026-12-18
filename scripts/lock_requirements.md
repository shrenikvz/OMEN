# Regenerating `requirements.txt`

`requirements.txt` is a **complete lockfile**: every package, direct and
transitive, pinned to an exact version. That is what makes the paper's numbers reproducible on a machine that installs
them months or years later. `requirements-direct.txt` is the annotated list of *direct*
dependencies and exists for humans; it is not an install target.

Regenerate the lock whenever a direct dependency is added, removed, or bumped.

## Procedure

1. Add/modify the entry in `requirements-direct.txt`, with a comment naming the
   component that needs it.

2. Build a clean environment from the direct list and let pip resolve:

   ```bash
   python3.11 -m venv /tmp/omen-lock && source /tmp/omen-lock/bin/activate
   pip install --upgrade pip
   pip install -r requirements-direct.txt
   ```

3. Freeze the result into the lockfile body, then restore the header comment
   and the CUDA section split from the previous `requirements.txt`:

   ```bash
   pip freeze > /tmp/frozen.txt
   ```

4. Verify the lockfile installs from scratch before committing it. A freeze can
   capture a package set pip will refuse to reinstall — this has happened here:

   ```bash
   pip install --dry-run --ignore-installed -r requirements.txt
   ```

   Exit status 0 is the requirement. If it reports `ResolutionImpossible`, the
   environment you froze was internally inconsistent (typically a package
   installed with `--no-deps`, or upgraded after its dependents were pinned).
   Find the offending pin from the reported line numbers, relax it to the
   version pip does resolve, and re-verify.

## Deliberate omissions

The reference is the environment of the paper's runs, recorded in
`paper_results_reproduce/envs/omen-jax.freeze.txt`. The lock
(`requirements.txt` + `requirements-cuda12.txt` + `requirements-omen.txt`)
equals that record except for two packages, which are in the record and
**not** in the lock:

```
hypothesis  sortedcontainers
```

Nothing under `src/`, `paper_results_reproduce/`, `tests/`, or
`other_algorithms/codes_jax/` imports them.

`torch` is intentionally absent. `cdt` declares it optional but does
`from torch.utils.data import Dataset` at import time, so `import cdt` fails —
both Sachs loaders (`paper_results_reproduce/case_4/common.py` and the SVI-DAG baseline's `data.py`)
detect that and read cdt's bundled resource CSVs directly instead. Do not add
torch to "fix" the import; it would pull a ~300 MB wheel that nothing uses.

## Packages held at the reference version

Everything that *is* imported is pinned to the exact reference version:
`jax`, `jaxlib`, `flax`, `optax`, `chex`, `dm-haiku`, `tensorflow-probability`,
`ott-jax`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`,
`networkx`, `tqdm`, `cdt`, `igraph`, `imageio`, `pytest`.
