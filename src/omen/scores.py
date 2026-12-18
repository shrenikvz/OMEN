'''
Scores module for OMEN: closed-form local marginal likelihoods of the explicit
order-modular model E.

Model E is the reference model of the exact-posterior benchmark.  Each node is
a Bayesian linear regression on its parents with the conjugate
normal-inverse-gamma (NIG) prior

    w | s2 ~ N(0, s2 * tau2 * I),   s2 ~ InvGamma(a0, b0),

so the marginal likelihood of a node given its parents is available in closed
form (a multivariate Student-t density).

The score takes a boolean parent mask over all D nodes so that parent sets of
different sizes share one compiled shape.  Non-parent columns are replaced by
identity rows in the posterior precision, which leaves log-determinants and
quadratic forms unchanged.

Author: Shrenik Zinage
'''

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln


# =============================================================================
# Normal-Inverse-Gamma Linear Model
# =============================================================================

@dataclass(frozen=True)
class NIGPrior:
    """Hyperparameters of the normal-inverse-gamma prior of one regression."""
    tau2: float = 1.0   # Prior variance of the weights, in units of the noise variance
    a0: float = 1.0     # Shape of the inverse-gamma prior on the noise variance
    b0: float = 1.0     # Scale of the inverse-gamma prior on the noise variance


def _nig_from_moments(FtF, Fty, yty, n, active, prior: NIGPrior):
    """
    Computes the log marginal likelihood from sufficient statistics of a
    masked design.

    Args:
        FtF: Gram matrix of all candidate features [D, D]
        Fty: Feature-target products [D]
        yty: Squared norm of the target (scalar)
        n: Number of observations
        active: True for the features in the regression [D]
        prior: NIG hyperparameters

    Returns:
        log m(y | active features) (scalar)
    """
    act = active.astype(FtF.dtype)
    # Posterior precision: active block F^T F + I / tau2, identity elsewhere
    A = FtF * act[:, None] * act[None, :] + jnp.diag(act / prior.tau2 + (1.0 - act))
    b = Fty * act
    L = jnp.linalg.cholesky(A)
    alpha = jax.scipy.linalg.solve_triangular(L, b, lower=True)
    quad = jnp.sum(alpha ** 2)                    # b^T A^-1 b
    logdetA = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
    k = jnp.sum(act)                              # number of active features
    # Posterior inverse-gamma parameters
    an = prior.a0 + 0.5 * n
    bn = prior.b0 + 0.5 * jnp.maximum(yty - quad, 1e-8)  # Residual is >= 0 up to rounding
    return (-0.5 * n * jnp.log(2.0 * jnp.pi) - 0.5 * k * jnp.log(prior.tau2) - 0.5 * logdetA
            + prior.a0 * jnp.log(prior.b0) - an * jnp.log(bn) + gammaln(an) - gammaln(prior.a0))


def linear_local_score(C, n, child, parents, prior: NIGPrior = NIGPrior()):
    """
    Computes log m(x_child | x_parents) for the linear-Gaussian NIG model.

    Args:
        C: Gram matrix X^T X of the data [D, D]
        n: Number of observations
        child: Index of the child node
        parents: Parent mask over all nodes [D] bool
        prior: NIG hyperparameters

    Returns:
        Log marginal likelihood of the child column (scalar)
    """
    # A node is never its own parent
    parents = parents & (jnp.arange(C.shape[0]) != child)
    return _nig_from_moments(C, C[:, child], C[child, child], n, parents, prior)


# =============================================================================
# Order-Modular Graph Prior
# =============================================================================

def log_order_modular_prior(num_parents, num_pred, rho):
    """
    Computes the log prior of a parent set given the set of predecessors.

    Every predecessor in the order is a parent independently with probability
    rho: log kappa(Pa | U) = |Pa| log rho + (|U| - |Pa|) log(1 - rho).

    This is the reference form of the prior.  The brute-force posterior test
    in ``tests/test_omen.py`` uses it to check ``exact.py``.

    Args:
        num_parents: Size of the parent set |Pa|
        num_pred: Number of predecessors |U|
        rho: Prior edge probability

    Returns:
        log kappa(Pa | U)
    """
    return num_parents * jnp.log(rho) + (num_pred - num_parents) * jnp.log1p(-rho)
