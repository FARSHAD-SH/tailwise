"""PROMETHEE II outranking with linear (V-shape with indifference) preferences.

For criterion ``j`` and alternatives ``a``, ``b`` let ``d`` be how much better ``a`` is
than ``b`` (sign flipped for criteria to minimise). The preference degree is

    P_j(a, b) = 0                    if d <= q_j
              = (d - q_j)/(p_j - q_j) if q_j < d < p_j
              = 1                    if d >= p_j

``q`` (indifference) and ``p`` (strict preference) are in the criterion's own units, so
a negligible difference stays negligible. The aggregated preference is
``pi(a, b) = sum_j w_j P_j(a, b)``, and the net flow is

    phi(a) = 1/(n-1) * sum_b [pi(a, b) - pi(b, a)].

Alternatives are ranked by decreasing ``phi``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Criterion:
    """One criterion: name, direction and preference thresholds (natural units)."""

    name: str
    maximise: bool
    q: float
    p: float


def promethee_ii(
    table: pd.DataFrame, criteria: list[Criterion], weights: dict[str, float]
) -> pd.DataFrame:
    """Rank the rows of ``table`` (alternatives x criteria values).

    Returns:
        DataFrame indexed by alternative with ``phi_plus``, ``phi_minus``, ``phi`` and
        ``rank`` (1 = best), sorted by rank.

    """
    alts = list(table.index)
    n = len(alts)
    total_w = sum(weights[c.name] for c in criteria)
    pi = np.zeros((n, n))
    for c in criteria:
        v = table[c.name].to_numpy(dtype=float)
        d = v[:, None] - v[None, :]
        if not c.maximise:
            d = -d
        if c.p <= c.q:
            raise ValueError(f"criterion {c.name}: need p > q")
        pref = np.clip((d - c.q) / (c.p - c.q), 0.0, 1.0)
        pi += weights[c.name] / total_w * pref
    np.fill_diagonal(pi, 0.0)
    denom = max(n - 1, 1)
    plus, minus = pi.sum(axis=1) / denom, pi.sum(axis=0) / denom
    out = pd.DataFrame(
        {"phi_plus": plus, "phi_minus": minus, "phi": plus - minus},
        index=pd.Index(alts, name=table.index.name),
    )
    out["rank"] = out["phi"].rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank")
