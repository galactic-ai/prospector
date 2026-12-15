"""The MLE of linear line amplitudes, as used by SpecModel.fit_mle_elines."""

import numpy as np
import pytest

from prospect.models import line_marginalisation as lm

X = np.linspace(-10.0, 10.0, 200)
SIGMA = np.full(X.size, 0.3)
IVAR = 1.0 / SIGMA**2
G = np.stack([np.exp(-0.5 * (X + 0.6) ** 2), np.exp(-0.5 * (X - 0.6) ** 2)], axis=1)


def toy(truth, seed):
    """Return toy data, the two lines of G at amplitudes ``truth`` with Gaussian noise."""
    return G @ np.asarray(truth) + np.random.default_rng(seed).normal(0.0, SIGMA)


def test_mle_matches_normal_equations():
    """The amplitudes and covariance are the MLE and its covariance (Johnson et al. App. E)."""
    data = toy([0.3, 4.0], seed=1)
    a, cov_hat, _ = lm.mle_amplitudes(data, IVAR, G)
    cov = np.linalg.inv(G.T @ (G * IVAR[:, None]))
    assert np.allclose(cov_hat, cov, rtol=1e-12)
    assert np.allclose(a, cov @ (G.T @ (IVAR * data)), rtol=1e-10)


def pinv_mle(resid, ivar, templates):
    """Return a_hat, Sigma and ln det Sigma the way fit_mle_elines did before the shared core."""
    sigma_inv = np.diag(ivar)
    cov = np.linalg.pinv(templates.T @ sigma_inv @ templates)
    return cov @ (templates.T @ sigma_inv @ resid), cov, np.linalg.slogdet(cov)[1]


def test_mle_matches_pinv():
    """For a well-conditioned precision the core equals the former pinv path to rounding."""
    data = toy([0.3, 4.0], seed=1)
    a, cov, ln_det = lm.mle_amplitudes(data, IVAR, G)
    a_p, cov_p, ln_det_cov_p = pinv_mle(data, IVAR, G)
    assert np.allclose(a, a_p, rtol=1e-12)
    assert np.allclose(cov, cov_p, rtol=1e-12)
    assert -ln_det == pytest.approx(ln_det_cov_p, abs=1e-12)


def test_mle_ill_conditioned_matches_pinv():
    """At condition number ~1e9 (two lines 1e-4 widths apart) the core and the pinv path agree to
    their rounding, about the condition number times machine precision."""
    x = np.linspace(-5, 5, 200)
    g = np.stack([np.exp(-0.5 * x**2), np.exp(-0.5 * (x - 1e-4) ** 2)], axis=1)
    ivar = np.full(x.size, 1 / 0.09)
    data = g @ [1.0, 2.0] + np.random.default_rng(1).normal(0, 0.3, x.size)
    a, _, ln_det = lm.mle_amplitudes(data, ivar, g)
    a_p, _, ln_det_cov_p = pinv_mle(data, ivar, g)
    assert np.allclose(a, a_p, rtol=1e-6)
    assert -ln_det == pytest.approx(ln_det_cov_p, abs=1e-6)


def test_mle_matrix_noise_equals_vector():
    """A diagonal inverse covariance matrix gives the same result as the inverse variance vector."""
    data = toy([0.3, 4.0], seed=1)
    vec = lm.mle_amplitudes(data, IVAR, G)
    mat = lm.mle_amplitudes(data, np.diag(IVAR), G)
    for v, m in zip(vec, mat):
        assert np.allclose(v, m, rtol=1e-12)


def test_mle_singular_raises():
    """Identical templates have a singular precision; the core raises instead of pinv's
    meaningless value (its covariance has a negative determinant there)."""
    data = toy([0.3, 4.0], seed=1)
    with pytest.raises(np.linalg.LinAlgError):
        lm.mle_amplitudes(data, IVAR, np.stack([G[:, 0], G[:, 0]], axis=1))
