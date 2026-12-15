"""Line amplitudes linear in the model: their maximum likelihood values, and the line columns.

Johnson et al. (2021, appendix E): with Gaussian data the likelihood is normal in the line
amplitudes about their MLE. ``SpecModel.fit_mle_elines`` uses :func:`mle_amplitudes` for the lines
it fits. A :class:`LineColumn` adds a group of lines whose flux is set by a rest-frame equivalent
width parameter (``SpecModel._column_spectrum``).
"""

from collections import namedtuple

import numpy as np

__all__ = ["LineColumn", "mle_amplitudes"]

LineColumn = namedtuple("LineColumn", ["name", "lines", "ew", "sigma", "velocity"],
                        defaults=("eline_sigma", None))
LineColumn.__doc__ = """A group of lines with the SPS line ratios, added to the SPS lines.

name : label of the column.
lines : SPS line names in the column.
ew : name of the parameter that holds the rest-frame equivalent width in Angstrom, summed over
    the lines.
sigma : name of the parameter that holds the intrinsic line width in km/s.
velocity : name of the parameter that holds a velocity offset in km/s, or None.
"""


def mle_amplitudes(resid, ivar, templates):
    """Return the MLE amplitudes, their covariance and ln det of their precision.

    Johnson et al. (2021, appendix E): a_hat = (G^T C^-1 G)^-1 G^T C^-1 resid and
    Sigma = (G^T C^-1 G)^-1, with C the data covariance.

    Parameters
    ----------
    resid : ndarray of shape (n,)
        Data minus the model without the amplitudes.
    ivar : ndarray of shape (n,) or (n, n)
        Inverse variance of each pixel (zero for pixels not fitted), or the inverse of the data
        covariance matrix.
    templates : ndarray of shape (n, k)
        Spectrum of each amplitude at unit amplitude.

    Returns
    -------
    amplitude : ndarray of shape (k,)
    covariance : ndarray of shape (k, k)
    ln_det_precision : float

    Raises
    ------
    numpy.linalg.LinAlgError
        If the precision G^T C^-1 G is not positive definite.
    """
    precision, rhs = _normal_equations(resid, ivar, templates)
    cov, ln_det = _invert(precision)
    return cov @ rhs, cov, ln_det


def _normal_equations(resid, ivar, templates):
    """Return G^T C^-1 G and G^T C^-1 resid for a vector or matrix inverse covariance."""
    ivar = np.asarray(ivar)
    weighted = templates * ivar[:, None] if ivar.ndim == 1 else ivar @ templates
    return templates.T @ weighted, weighted.T @ resid


def _invert(precision):
    """Return the inverse and ln det of a positive definite matrix, scaled to unit diagonal."""
    d = np.sqrt(np.diag(precision))
    chol = np.linalg.cholesky(precision / np.outer(d, d))
    inv = np.linalg.inv(chol)
    ln_det = 2 * np.sum(np.log(np.diag(chol))) + 2 * np.sum(np.log(d))
    return (inv.T @ inv) / np.outer(d, d), ln_det
