"""Sensitivity of the PROMETHEE II ranking to the criteria weights."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tailwise.mcda.promethee import Criterion, promethee_ii


def one_at_a_time(
    table: pd.DataFrame,
    criteria: list[Criterion],
    weights: dict[str, float],
    steps: int = 21,
) -> pd.DataFrame:
    """Sweep each criterion's weight from 0 to 1, rescaling the others proportionally.

    Returns:
        Long table with columns ``criterion``, ``weight``, ``alternative``, ``phi``,
        ``rank``.

    """
    rows = []
    names = [c.name for c in criteria]
    for name in names:
        rest = {k: weights[k] for k in names if k != name}
        rest_sum = sum(rest.values())
        for w in np.linspace(0.0, 1.0, steps):
            if rest_sum > 0:
                ws = {k: (1 - w) * v / rest_sum for k, v in rest.items()}
            else:
                ws = {k: (1 - w) / len(rest) for k in rest}
            ws[name] = float(w)
            r = promethee_ii(table, criteria, ws)
            for alt, row in r.iterrows():
                rows.append(
                    {
                        "criterion": name,
                        "weight": float(w),
                        "alternative": alt,
                        "phi": row["phi"],
                        "rank": int(row["rank"]),
                    }
                )
    return pd.DataFrame(rows)


def dirichlet_rank_acceptability(
    table: pd.DataFrame,
    criteria: list[Criterion],
    weights: dict[str, float],
    concentration: float = 50.0,
    n_samples: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Share of weight samples in which each alternative takes each rank.

    Weights are drawn from a Dirichlet distribution centred on ``weights``. A higher
    ``concentration`` keeps samples closer to the given weights.

    Returns:
        DataFrame indexed by alternative, one column per rank (``rank_1``, ...).

    """
    names = [c.name for c in criteria]
    alpha = np.array([max(weights[n], 1e-6) for n in names]) * concentration
    rng = np.random.default_rng(seed)
    counts = pd.DataFrame(
        0, index=table.index, columns=[f"rank_{i + 1}" for i in range(len(table))]
    )
    for w in rng.dirichlet(alpha, size=n_samples):
        r = promethee_ii(table, criteria, dict(zip(names, w, strict=True)))
        for alt, rank in r["rank"].items():
            counts.at[alt, f"rank_{rank}"] += 1
    return counts / n_samples
