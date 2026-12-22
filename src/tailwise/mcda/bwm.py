"""Best-Worst Method (BWM), linear model.

The decision maker names the best (most important) and worst (least important)
criterion and gives two comparison vectors on a 1-9 scale:

* ``best_to_others[j]``: how much more important the best criterion is than ``j``;
* ``others_to_worst[j]``: how much more important ``j`` is than the worst criterion.

The linear BWM (Rezaei, 2016, Omega 64) finds weights ``w`` that solve

    min xi  s.t.  |w_B - a_Bj w_j| <= xi,  |w_j - a_jW w_W| <= xi,  sum w = 1,  w >= 0.

``xi`` measures how far the comparisons are from perfectly consistent. The
input-based consistency ratio of Liang, Brunelli and Rezaei (2020, Omega 96) is also
reported:

    CR_j = |a_Bj * a_jW - a_BW| / (a_BW^2 - a_BW),   CR = max_j CR_j

It is 0 for perfectly consistent comparisons and grows as they contradict each other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class BWMResult:
    """Weights and consistency of a BWM run."""

    weights: dict[str, float]
    xi: float
    """Optimal value of the linear model (0 = perfectly consistent)."""
    consistency_ratio: float
    """Input-based consistency ratio (0 = perfectly consistent)."""


def bwm_weights(
    criteria: list[str],
    best: str,
    worst: str,
    best_to_others: dict[str, float],
    others_to_worst: dict[str, float],
) -> BWMResult:
    """Derive criteria weights with the linear Best-Worst Method."""
    if set(best_to_others) != set(criteria) or set(others_to_worst) != set(criteria):
        raise ValueError("comparison vectors must cover exactly the criteria")
    if best_to_others[best] != 1 or others_to_worst[worst] != 1:
        raise ValueError("best_to_others[best] and others_to_worst[worst] must be 1")
    if best_to_others[worst] != others_to_worst[best]:
        raise ValueError("a_BW must be the same in both vectors")
    n = len(criteria)
    ib, iw = criteria.index(best), criteria.index(worst)
    # Variables: w_0..w_{n-1}, xi. Minimise xi.
    c = np.zeros(n + 1)
    c[-1] = 1.0
    rows, rhs = [], []

    def add_abs(coef: np.ndarray) -> None:
        # |coef . w| <= xi  ->  coef.w - xi <= 0  and  -coef.w - xi <= 0
        rows.append(np.append(coef, -1.0))
        rows.append(np.append(-coef, -1.0))
        rhs.extend([0.0, 0.0])

    for j, name in enumerate(criteria):
        coef = np.zeros(n)
        coef[ib] += 1.0
        coef[j] -= best_to_others[name]
        add_abs(coef)
        coef = np.zeros(n)
        coef[j] += 1.0
        coef[iw] -= others_to_worst[name]
        add_abs(coef)
    a_eq = np.append(np.ones(n), 0.0)[None, :]
    res = linprog(
        c,
        A_ub=np.array(rows),
        b_ub=rhs,
        A_eq=a_eq,
        b_eq=[1.0],
        bounds=[(0, None)] * (n + 1),
        method="highs",
    )
    if not res.success:  # pragma: no cover
        raise RuntimeError(f"BWM LP failed: {res.message}")
    w = res.x[:n]

    a_bw = best_to_others[worst]
    if a_bw > 1:
        cr = max(
            abs(best_to_others[j] * others_to_worst[j] - a_bw) / (a_bw * a_bw - a_bw)
            for j in criteria
        )
    else:
        cr = 0.0
    return BWMResult(dict(zip(criteria, map(float, w), strict=True)), float(res.x[-1]), cr)
