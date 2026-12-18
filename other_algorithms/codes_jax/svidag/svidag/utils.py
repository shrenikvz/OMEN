'''
Utility functions for the SVIDAG.

Author: Shrenik Zinage
'''

from functools import lru_cache
import numpy as np
from typing import Tuple
import jax
import jax.numpy as jnp
import jax.random as jrand
import jax.scipy as jsc
import jax.scipy.special as jsp

from . import config

# Singleton to cache the compute device across calls
_compute_device = None


def log_device_info():
    """Print device information and return the preferred compute device."""
    print("JAX devices:", jax.devices())
    print("Default backend:", jax.default_backend())
    try:
        device = jax.devices("gpu")[0]
        print(f"✓ GPU detected: {device}")
    except (RuntimeError, IndexError):
        # Fall back to CPU if no GPU available
        device = jax.devices()[0]
        print(f"⚠ No GPU found - running on {device.platform.upper()}")
    return device


def get_compute_device():
    """Lazily determine the compute device to mirror original behavior."""
    global _compute_device
    if _compute_device is None:
        _compute_device = log_device_info()
    return _compute_device


def to_device(array):
    """Move data to the default compute device (GPU when available)."""
    return jax.device_put(array, device=get_compute_device())


def to_numpy(array):
    """Safely move JAX arrays back to host NumPy for plotting/logging."""
    if isinstance(array, np.ndarray):
        return array
    try:
        # device_get handles async transfer from GPU to host
        return np.asarray(jax.device_get(array))
    except (TypeError, ValueError):
        return np.asarray(array)


def linear_anneal(it: float, total: float, start: float, end: float):
    """
    Linearly anneals the value from start to end over total iterations.
    """
    # Clip ensures t ∈ [0, 1] even if it > total
    t = jnp.clip(it / total, 0.0, 1.0)
    return (1.0 - t) * start + t * end


def center_order_potentials(r):
    """
    Remove the mean shift from each order-potential vector.

    The Sinkhorn ordering construction only depends on relative node scores, so
    the common-shift direction in r is structurally unidentifiable. Centering r
    makes that explicit and keeps downstream geometry focused on order-relevant
    differences between nodes.
    """
    return r - jnp.mean(r, axis=-1, keepdims=True)


@lru_cache(maxsize=None)
def offdiag_indices(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns the off-diagonal indices of an n x n matrix.
    Used for vectorizing operations on edge parameters (excluding self-loops).
    """
    mask = np.ones((n, n), dtype=np.float32) - np.eye(n, dtype=np.float32)
    return np.where(mask)


@lru_cache(maxsize=None)
def _strict_lower_triangular_mask(n: int):
    """Cache the DAG-order mask constant used by Sinkhorn-based ordering."""
    return jnp.tril(jnp.ones((n, n), dtype=jnp.float32), k=-1)


def vec_to_offdiag_matrix(vec, n: int):
    """
    Converts a flat vector of n*(n-1) elements to an n×n matrix with zeros on diagonal.
    Maps flow outputs (gamma logits) to adjacency-shaped matrices.
    """
    idx = offdiag_indices(n)
    mat = jnp.zeros((n, n), dtype=vec.dtype)
    # JAX functional update: mat.at[idx].set(vec) returns new array
    return mat.at[idx].set(vec)


def mat_offdiag_to_vec(mat):
    """
    Extracts off-diagonal elements from matrix to flat vector.
    Inverse of vec_to_offdiag_matrix.
    """
    n = mat.shape[-1]
    idx = offdiag_indices(n)
    return mat[idx]


def sample_logistic_noise(key, shape):
    """
    Samples from the standard Logistic(0,1) distribution using inverse CDF.
    Used as the noise source for Gumbel-Softmax / Concrete relaxation.
    """
    # Clamp to (1e-6, 1-1e-6) to avoid log(0) numerical issues
    u = jrand.uniform(key, shape=shape, minval=1e-6, maxval=1.0 - 1e-6)
    # Inverse CDF of logistic: log(u / (1-u))
    return jnp.log(u) - jnp.log1p(-u)


def logistic_concrete(key, logits, temperature):
    """
    Gumbel-Softmax / Concrete relaxation of Bernoulli variables.
    Returns continuous samples in (0, 1) that approximate hard 0/1 as temperature → 0.

    Args:
        key: JAX PRNG key
        logits: Log-odds γ for edge probabilities
        temperature: Controls sharpness; lower = closer to discrete

    Returns:
        Relaxed Bernoulli samples ∈ (0, 1)
    """
    r = sample_logistic_noise(key, logits.shape)
    # Sigmoid of (logit + noise) / temp gives Concrete relaxation
    return jax.nn.sigmoid((logits + r) / temperature)


def sinkhorn_normalization(X, n_iters=config.sinkhorn_iters, eps=config.sinkhorn_eps):
    """
    Iteratively normalizes rows and columns to produce a doubly-stochastic matrix.
    Used to relax permutation matrices for differentiable DAG ordering.

    Args:
        X: Non-negative matrix to normalize
        n_iters: Number of alternating row/column normalization iterations
        eps: Small constant for numerical stability in division

    Returns:
        Approximately doubly-stochastic matrix (rows and columns sum to ~1/n)
    """
    def body(_, x):
        # Alternating projections: normalize rows, then columns
        x = x / (jnp.sum(x, axis=1, keepdims=True) + eps)
        x = x / (jnp.sum(x, axis=0, keepdims=True) + eps)
        return x

    # Initial global normalization ensures bounded starting point
    X = X / (jnp.sum(X, axis=(0, 1), keepdims=True) + eps)
    # fori_loop is JIT-friendly fixed iteration count loop
    return jax.lax.fori_loop(0, n_iters, body, X)


def log_sinkhorn_normalization(log_K, n_iters=config.sinkhorn_iters):
    """
    Doubly-stochastic projection carried out entirely in log space.

    The probability-space version above is only safe while ``exp`` of the
    score matrix stays in float32 range. Here the scores are
    ``S0(r)/tau`` with ``|S0| ~ ||r||*m``, so the spread grows like
    ``||r||*m/tau`` -- 250*||r|| at m=25, tau=0.1. Past a spread of ~87 the
    smallest entries of ``exp(logits - max)`` underflow to *exactly* zero,
    and because the row/column step maps ``0 -> 0/(0+eps) = 0``, zeros are an
    absorbing state: no number of further iterations can recover them. The
    result stops being doubly stochastic (observed row sums 0.0 to 3.0 at
    ||r||=1.5) and M_tau decorrelates from the hard mask it is supposed to
    relax, which zeroes the only gradient path to the edge logits.

    Working in log space with logsumexp removes the underflow entirely and
    agrees with the probability-space result to ~1e-6 wherever that one is
    still valid.
    """
    def body(_, lk):
        lk = lk - jsp.logsumexp(lk, axis=1, keepdims=True)
        lk = lk - jsp.logsumexp(lk, axis=0, keepdims=True)
        return lk

    log_K = log_K - jsp.logsumexp(log_K)
    return jax.lax.fori_loop(0, n_iters, body, log_K)


def build_P_tau(r, tau):
    """
    Constructs soft permutation matrix P_τ(r) from order potentials r.
    P_τ approaches a hard permutation as τ → 0.

    The construction follows: P = Sinkhorn(exp(S/τ)) where S = r ⊗ o^T
    with o = (m, m-1, ..., 1) so that P sorts indices by descending potential.

    Args:
        r: Order potential vector of shape (m,) - encodes node ordering
        tau: Temperature controlling softness of permutation

    Returns:
        Soft permutation matrix P_τ of shape (m, m)
    """
    r = center_order_potentials(r)
    n = r.shape[0]

    if config.sinkhorn_scale_invariant:
        # M(r) reads only the ranks of r, so rescaling r leaves the hard mask
        # untouched -- but it rescales these logits, and with them how soft the
        # relaxation is. Normalising makes tau the only control on softness,
        # instead of tau/rms(r) drifting as the particles spread.
        rms = jnp.sqrt(jnp.mean(r ** 2))
        r = r / jnp.maximum(rms, 1e-6)

    o = jnp.arange(n, 0, -1, dtype=r.dtype)  # Position weights: (m, m-1, ..., 1)
    S0 = jnp.outer(r, o)
    
    logits = S0 / tau
    if config.sinkhorn_log_space:
        # Normalise in log space: exp() of these logits underflows to exactly
        # zero once ||r|| grows, and the probability-space iteration cannot
        # recover from a zero. See log_sinkhorn_normalization.
        return jnp.exp(log_sinkhorn_normalization(logits, n_iters=config.sinkhorn_iters))
    logits = logits - jnp.max(logits)
    K = jnp.exp(logits)
    return sinkhorn_normalization(K, n_iters=config.sinkhorn_iters, eps=config.sinkhorn_eps)


def build_mask_M_tau(r, tau):
    """
    Constructs the DAG acyclicity mask M_τ from order potentials.
    
    M_τ = P @ L_strict @ P^T where L_strict is strict lower triangular.
    This ensures M_τ[i,j] ≈ 1 only if node j precedes node i in the ordering,
    enforcing acyclicity: edges can only go from earlier to later nodes.

    Args:
        r: Order potential vector determining node ordering
        tau: Temperature for soft permutation

    Returns:
        Mask matrix M_τ with M[i,j] ≈ 1 if edge j→i is allowed (DAG-consistent)
    """
    n = r.shape[0]
    P = build_P_tau(r, tau)
    l_strict = _strict_lower_triangular_mask(n)
    # P @ L @ P^T transforms the constraint to the soft permutation basis
    return P @ l_strict @ P.T


def build_mask_M_hard(r):
    """
    Constructs the hard DAG acyclicity mask M(r) = P(r) L P(r)^T, where P(r)
    is the permutation that sorts indices by descending potential and L is the
    strictly lower triangular matrix of ones.

    Computed without materializing P(r): with ranks[i] the position of node i
    in the descending sort of r, P L P^T has entry [i, j] equal to
    1{ranks[i] > ranks[j]}, i.e. an edge j -> i (A[i, j] = 1) is allowed
    exactly when j precedes i in the topological order.

    Args:
        r: Order potential vector of shape (m,)

    Returns:
        Binary mask M(r) of shape (m, m); B ⊙ M(r) is a DAG for any binary B.
    """
    ranks = jnp.argsort(jnp.argsort(-r))
    return (ranks[:, None] > ranks[None, :]).astype(jnp.float32)


def gaussian_logpdf(x, mu, sigma):
    """Element-wise Gaussian log-PDF: log N(x | mu, sigma²)."""
    var = sigma**2
    return -0.5 * ((x - mu) ** 2 / var + jnp.log(2 * jnp.pi * var))


def gaussian_logpdf_diag(x, mu, sigma_vec):
    """Log-PDF of diagonal Gaussian: log N(x | mu, diag(sigma_vec²))."""
    var = sigma_vec**2
    return -0.5 * (
        jnp.sum(((x - mu) ** 2) / var, axis=-1) + jnp.sum(jnp.log(2 * jnp.pi * var))
    )


def std_normal_logpdf(z):
    """Log-PDF of standard normal N(0, I). Used for base distribution in flows."""
    return -0.5 * (jnp.sum(z**2, axis=-1) + z.shape[-1] * jnp.log(2 * jnp.pi))


def logistic_beta_logpdf_gamma(gamma_mat, alpha_mat, beta_mat):
    """
    Computes log p(γ) under Logistic-Beta prior: sigmoid(γ) ~ Beta(α, β).
    
    This is the domain-informed prior where α, β encode expert beliefs about
    edge probabilities. The logistic transform maps real-valued γ to (0,1).

    Args:
        gamma_mat: Edge logits γ in matrix form (m×m)
        alpha_mat: Beta distribution α parameters (m×m)
        beta_mat: Beta distribution β parameters (m×m)

    Returns:
        Scalar log-probability summed over all off-diagonal edges
    """
    # Extract off-diagonal elements (exclude self-loops)
    gamma = mat_offdiag_to_vec(gamma_mat)
    alpha = mat_offdiag_to_vec(alpha_mat)
    beta = mat_offdiag_to_vec(beta_mat)
    # Transform to (0,1) via sigmoid for Beta density evaluation
    s = jax.nn.sigmoid(gamma)
    s = jnp.clip(s, 1e-8, 1 - 1e-8)  # Numerical stability for log
    # Beta log-PDF: log B(α,β)^-1 + (α-1)log(s) + (β-1)log(1-s)
    # Here we use the simplified form with α*log(s) + β*log(1-s)
    term = -jsp.betaln(alpha, beta) + alpha * jnp.log(s) + beta * jnp.log1p(-s)
    return jnp.sum(term)


def get_prior_matrix(scenario: str, node_names, true_adj_np, num_nodes=2):
    """
    Constructs prior edge probability matrix p_ij for different experimental scenarios.
    
    Scenarios test how domain knowledge (correct vs incorrect priors) affects learning:
    - strong_correct: High confidence on true edges (0.99 true, 0.01 false)
    - strong_incorrect: High confidence on reversed edges (misleading prior)
    - noninformative: Uniform 0.5 (no domain knowledge)

    Args:
        scenario: One of the above scenario names
        node_names: List of node names (unused, kept for API compatibility)
        true_adj_np: Ground truth adjacency matrix
        num_nodes: Number of nodes in the graph

    Returns:
        p_prior: Matrix of prior edge probabilities with zeros on diagonal
    """
    diag_mask = jnp.eye(num_nodes)
    true = jnp.array(true_adj_np)
    # "Wrong" prior assigns high probability to reversed edges (transposed)
    wrong = jnp.transpose(true) * (1 - diag_mask)

    if scenario == "strong_correct":
        p_prior = true * 0.99 + (1 - true) * 0.01
    elif scenario == "strong_incorrect":
        p_prior = wrong * 0.99 + (1 - wrong) * 0.01
    elif scenario == "noninformative":
        p_prior = jnp.full((num_nodes, num_nodes), 0.5, dtype=jnp.float32)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    # Zero out diagonal: no self-loops allowed
    return p_prior * (1 - diag_mask)


def compute_nu_matrix(p_prior):
    """
    Computes concentration parameter ν for Beta prior from edge probabilities.
    
    ν controls how peaked the Beta(α, β) distribution is around p_prior.
    Higher ν = stronger prior belief. Formula: ν = ν_min + κ * |p - 0.5|^γ
    
    This makes priors closer to 0 or 1 more confident (higher ν).

    Args:
        p_prior: Prior edge probability matrix

    Returns:
        nu: Concentration parameter matrix (zeros on diagonal)
    """
    # Distance from uncertainty (0.5) determines confidence
    abs_term = jnp.abs(p_prior - 0.5)
    nu = config.NU_MIN + config.PR_PREC_KAPPA * jnp.power(abs_term, config.PR_PREC_GAMMA)
    diag_mask = jnp.eye(p_prior.shape[0], dtype=jnp.float32)
    return nu * (1 - diag_mask)


def compute_alpha_beta_from_prior(p_prior):
    """
    Converts prior probabilities to Beta distribution parameters.
    
    For Beta(α, β): mean = α/(α+β) = p, concentration = α + β ≈ ν.
    We use α = ν*p + 1, β = ν*(1-p) + 1 to ensure α, β ≥ 1.

    Args:
        p_prior: Prior edge probability matrix

    Returns:
        alpha, beta: Beta distribution parameters, shape matches p_prior
    """
    nu = compute_nu_matrix(p_prior)
    # +1 ensures proper Beta distribution (α, β > 0)
    alpha = nu * p_prior + 1.0
    beta = nu * (1.0 - p_prior) + 1.0
    return alpha, beta


def gaussian_likelihood_logsum(x_true, x_pred, noise_scales, include_const=True):
    """
    Computes Gaussian observation log-likelihood: Σ log N(x_true | x_pred, σ²).
    
    Separates MSE term from normalizing constant for optional exclusion
    (constant can be dropped when noise_scales are fixed, not learned).

    Args:
        x_true: Observed data [N, m]
        x_pred: Model predictions [N, m]
        noise_scales: Per-node observation noise σ [m]
        include_const: If False, omit -0.5*N*log(2πσ²) term
 
    Returns:
        ll_mse: Data-fit term -0.5 * Σ((x-μ)²/σ²)
        ll_const: Normalizing constant (0 if include_const=False)
    """
    var = noise_scales**2 + 1e-6  # Small epsilon prevents division by zero
    ll_mse = -0.5 * jnp.sum(((x_true - x_pred) ** 2) / var)
    ll_const = 0.0
    if include_const:
        # Constant term: -0.5 * N * Σ_i log(2πσ_i²)
        ll_const = -0.5 * x_true.shape[0] * jnp.sum(jnp.log(2 * jnp.pi * var))
    return ll_mse, ll_const


# Graph metrics live in omen.metrics, the single implementation that the
# benchmark scorer and every method share; re-exported here for this package.
from omen.metrics import (  # noqa: E402,F401
    _compute_auroc_from_flat,
    compute_metrics,
    dag_to_cpdag,
    compute_shd_cpdag,
    compute_tpr_cpdag,
    compute_f1_cpdag,
    compute_brier_cpdag,
    compute_auroc_cpdag,
    compute_metrics_cpdag,
    compute_expected_metrics,
    _get_unique_dags_and_probs,
    compute_posterior_entropy,
    compute_coverage_probability,
    compute_expected_metrics_cpdag,
    _get_unique_cpdags_and_probs,
    compute_posterior_entropy_cpdag,
    compute_coverage_probability_cpdag,
)


def _combine_svgd_terms(attract, repel, repel_scale=1.0):
    """
    Combine the attractive and repulsive halves of the SVGD update.

    ``config.svgd_repulsion_weight`` scales the repulsion; when
    ``config.svgd_repulsion_max_ratio`` is set, the repulsion is additionally
    capped at that multiple of the attraction norm, per particle. The cap
    exists because the median-heuristic bandwidth collapses as the particles
    agree, which makes the repulsion diverge exactly when consensus is forming
    while the attraction stays bounded by the particle-gradient clip. See the
    note in config.py.
    """
    repel = float(config.svgd_repulsion_weight) * repel_scale * repel
    ratio = config.svgd_repulsion_max_ratio
    if ratio is not None:
        a = jnp.linalg.norm(attract, axis=-1, keepdims=True)
        r = jnp.linalg.norm(repel, axis=-1, keepdims=True)
        repel = repel * jnp.minimum(1.0, float(ratio) * a / (r + 1e-12))
    return attract + repel


def compute_svgd_update(particles, grads_logp, kernel_points=None, feature_fn=None,
                        repel_scale=1.0):
    """
    Computes Stein Variational Gradient Descent update direction.
    
    SVGD approximates the gradient of KL divergence using kernel-based
    functional gradient descent. The update balances:
    - Attraction: particles follow gradient of log target (grads_logp)
    - Repulsion: particles spread out via kernel gradient term
    
    Uses RBF kernel with median heuristic for bandwidth selection.

    Args:
        particles: [K, m] array of K particles in m-dimensional space
        grads_logp: [K, m] gradients ∇log p(x) evaluated at each particle
        kernel_points: Optional [K, m] representation used only for the SVGD
            kernel geometry when the kernel is linear in the particle space.
        feature_fn: Optional differentiable feature map g(x). When provided,
            the RBF kernel is computed in feature space:
            k(x_j, x_i) = exp(-||g(x_j) - g(x_i)||² / h).
            The repulsive term then uses the exact chain rule
            ∇_{x_j} k(g(x_j), g(x_i)).

    Returns:
        phi: [K, m] update direction for each particle
    """
    K, m = particles.shape
    if feature_fn is not None:
        features = jax.vmap(feature_fn)(particles)  # [K, d]
        diff = features[:, None, :] - features[None, :, :]  # [K, K, d]
        dists_sq = jnp.sum(diff**2, axis=-1)

        med_sq = jnp.median(dists_sq)
        h = med_sq / jnp.log(K + 1.0)
        h = jnp.maximum(h, 1e-6)

        k_mat = jnp.exp(-dists_sq / h)  # [K, K]
        sum_score = jnp.dot(k_mat.T, grads_logp)  # [K, m]

        # Forward mode: the feature map g: R^m -> R^d is tall (m=25 -> d=625
        # for the M_tau feature), so jacfwd needs m JVPs where jacrev needs d
        # VJPs -- a d/m = 25x reduction in passes through the 300-step Sinkhorn
        # fori_loop, and no reverse-mode tape over those 300 states. The
        # Jacobian returned is identical.
        jacobians = jax.vmap(jax.jacfwd(feature_fn))(particles)  # [K, d, m]
        projected_diff = jnp.einsum("kdm,kid->kim", jacobians, diff)
        grad_k = -2.0 / h * k_mat[..., None] * projected_diff  # [K, K, m]
        sum_grad_k = jnp.sum(grad_k, axis=0)  # [K, m]
        return _combine_svgd_terms(sum_score / K, sum_grad_k / K, repel_scale)

    if kernel_points is None:
        kernel_points = particles

    # Compute pairwise squared distances: ||x_j - x_i||²
    diff = kernel_points[:, None, :] - kernel_points[None, :, :]  # [K, K, m]
    dists_sq = jnp.sum(diff**2, axis=-1)                  # [K, K]

    # Median heuristic: h = median(distances²) / log(K+1)
    # Adapts bandwidth to particle spread; +1 prevents log(1)=0
    med_sq = jnp.median(dists_sq)
    h = med_sq / jnp.log(K + 1.0)
    h = jnp.maximum(h, 1e-6)  # Prevent division by zero

    # RBF kernel: k(x_j, x_i) = exp(-||x_j - x_i||² / h)
    k_mat = jnp.exp(-dists_sq / h)  # [K, K]

    # Kernel gradient: ∇_{x_j} k(x_j, x_i) = -2/h * (x_j - x_i) * k(x_j, x_i)
    grad_k = -2.0 / h * diff * k_mat[..., None]  # [K, K, m]

    # Repulsive term: encourages particle diversity
    sum_grad_k = jnp.sum(grad_k, axis=0)         # [K, m]

    # Attractive term: kernel-weighted average of score functions
    sum_score = jnp.dot(k_mat.T, grads_logp)     # [K, m]

    # SVGD update: Φ(x_i) = (1/K) Σ_j [k(x_j, x_i) ∇log p(x_j) + ∇_{x_j} k(x_j, x_i)]
    return _combine_svgd_terms(sum_score / K, sum_grad_k / K, repel_scale)
