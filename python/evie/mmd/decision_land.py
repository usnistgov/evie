"""
Decision-landscape computation for MMD parameter studies.

Mirrors the MATLAB ``MMD/decision_land.m`` location: the pure
acceptance/rejection bookkeeping lives next to the MMD pipeline, while the
visualization (``plot_decision``, ``plot_study1``/``2``, ``plot_scale_sweep``)
remains in ``Plots/``.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class DecisionLandResult:
    """Result container for decision landscape analysis."""
    ambig: np.ndarray       # Ambiguity (4 * pr_accept * pr_reject)
    pr_reject: np.ndarray   # Probability of rejection
    pr_accept: np.ndarray   # Probability of acceptance (fail to reject)


def decision_land(
    r_vals: np.ndarray,
    nre_vals: np.ndarray,
    MMD: np.ndarray,
    rslt: np.ndarray
) -> DecisionLandResult:
    """
    Compute acceptance/rejection probabilities and ambiguity.

    Loops over MMD responses, aggregates binary accept/reject outcomes across
    quadrature discretizations, corrects for missing data (NaN entries),
    and returns the ambiguity metric defined as 4*pr_accept*pr_reject.

    Parameters
    ----------
    r_vals : ndarray
        Vector of r-values (dimensionality parameter).
    nre_vals : ndarray
        Vector of n-values (quadrature points).
    MMD : ndarray, shape (len(r_vals), len(nre_vals), n_responses)
        3D array of MMD statistics.
    rslt : ndarray, shape (len(r_vals), len(nre_vals), n_responses)
        3D array of decision outcomes (1 = fail to reject / accept).

    Returns
    -------
    result : DecisionLandResult
        Contains ambig, pr_reject, pr_accept arrays.
        Each has shape (len(r_vals), n_responses).

    Notes
    -----
    - Ambiguity = 4 * pr_accept * pr_reject
    - Maximum ambiguity = 1 when pr_accept = pr_reject = 0.5
    - Ambiguity = 0 when decision is unanimous

    Examples
    --------
    >>> result = decision_land(r_vals, nre_vals, MMD, rslt)
    >>> print(f"Max ambiguity at r={r_vals[np.argmax(result.ambig[:, 0])]}")
    """
    n_r = len(r_vals)
    n_responses = MMD.shape[2] if MMD.ndim == 3 else 1

    # Handle 2D input (single response)
    if MMD.ndim == 2:
        MMD = MMD[:, :, np.newaxis]
        rslt = rslt[:, :, np.newaxis]

    # Preallocate
    pr_reject = np.zeros((n_r, n_responses))
    pr_accept = np.zeros((n_r, n_responses))
    ambig = np.zeros((n_r, n_responses))

    # Loop over MMD responses
    for ii in range(n_responses):
        for i in range(n_r):
            # Get non-NaN entries for this r-value
            valid_mask = ~np.isnan(rslt[i, :, ii])
            n_valid = np.sum(valid_mask)

            if n_valid > 0:
                # rslt=1 means "accept" (fail to reject)
                # rslt=0 means "reject"
                pr_accept[i, ii] = np.sum(rslt[i, valid_mask, ii]) / n_valid
                pr_reject[i, ii] = np.sum(1 - rslt[i, valid_mask, ii]) / n_valid
            else:
                pr_accept[i, ii] = np.nan
                pr_reject[i, ii] = np.nan

        # Compute ambiguity: maximum when pr_accept = pr_reject = 0.5
        ambig[:, ii] = 4 * pr_accept[:, ii] * pr_reject[:, ii]

    return DecisionLandResult(
        ambig=ambig,
        pr_reject=pr_reject,
        pr_accept=pr_accept
    )
