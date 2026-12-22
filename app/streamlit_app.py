"""tailwise decision-support app.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import streamlit as st

from tailwise.config import Config, load_config
from tailwise.data.generator import generate
from tailwise.mcda.bwm import bwm_weights
from tailwise.mcda.promethee import Criterion, promethee_ii
from tailwise.mcda.sensitivity import dirichlet_rank_acceptability, one_at_a_time
from tailwise.plan.rolling import run_rolling
from tailwise.plan.types import initial_state
from tailwise.sim.montecarlo import simulate
from tailwise.viz import mc_distributions, weight_sensitivity

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))

st.set_page_config(page_title="tailwise", layout="wide")
st.title("tailwise: tail assignment + maintenance planning")
st.caption(
    "Synthetic data only. Pick a scenario, change hangar capacity, and compare plan "
    "variants on cost, availability, schedule stability and utilisation."
)

# ---- sidebar -------------------------------------------------------------------------
with st.sidebar:
    st.header("Scenario")
    name = st.selectbox("Config", [p.stem for p in CONFIGS], index=0)
    base_cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    a_slots = st.slider(
        "Line-hangar slots per night (A-checks)", 0, 3, base_cfg.maintenance.a_check.slots_per_night
    )
    c_slots = st.slider("Heavy-hangar places (C-checks)", 0, 2, base_cfg.maintenance.c_check.slots)
    days = st.slider("Days to plan", 3, base_cfg.planning.n_days, min(7, base_cfg.planning.n_days))
    st.header("Planners")
    use_opt = st.checkbox("Optimised (MILP)", value=name == "small")
    use_rob = st.checkbox("Robust (MILP + hub standby)", value=False)
    tl = st.number_input("MILP seconds per window", 5, 300, 20)
    runs = st.slider("Monte Carlo runs", 20, 500, 100, step=20)
    st.caption(
        "The rule-based baseline takes seconds. The MILP re-solves a 7-day window every "
        "day, so it can take a while on the 36-aircraft scenarios."
    )
    go = st.button("Run", type="primary")


def with_capacity(cfg: Config, a: int, c: int) -> Config:
    """Return ``cfg`` with different hangar capacities."""
    m = cfg.maintenance
    return dataclasses.replace(
        cfg,
        maintenance=dataclasses.replace(
            m,
            a_check=dataclasses.replace(m.a_check, slots_per_night=a),
            c_check=dataclasses.replace(m.c_check, slots=c),
        ),
    )


@st.cache_data(show_spinner=False)
def run_variants(
    name: str, a: int, c: int, days: int, variants: tuple[str, ...], tl: float, n_runs: int
):
    """Plan, simulate and score the chosen variants (cached per input)."""
    cfg = with_capacity(load_config(ROOT / "configs" / f"{name}.yaml"), a, c)
    sc = generate(cfg)
    s0 = initial_state(sc)
    kpis, mc, windows = [], [], []
    for v in variants:
        r = run_rolling(sc, v, n_days=days, time_limit_s=tl)
        kpis.append(r.kpis.as_dict() | {"wall_s": r.wall_s})
        sim = simulate(sc, r.plan, s0, n_runs=n_runs)
        sim.insert(0, "variant", v)
        mc.append(sim)
        w = r.windows.copy()
        w.insert(0, "variant", v)
        windows.append(w)
    return (
        pd.DataFrame(kpis).set_index("planner"),
        pd.concat(mc, ignore_index=True),
        pd.concat(windows, ignore_index=True),
    )


variants = ("baseline",) + (("optimised",) if use_opt else ()) + (("robust",) if use_rob else ())
if not go and "last" not in st.session_state:
    st.info("Set the scenario on the left and press **Run**.")
    st.stop()
if go:
    with st.spinner(f"Planning {', '.join(variants)} over {days} days ..."):
        st.session_state["last"] = (
            run_variants(name, a_slots, c_slots, days, variants, float(tl), runs),
            base_cfg,
        )
(kpis, mc, windows), cfg = st.session_state["last"]

# ---- KPIs ----------------------------------------------------------------------------
st.subheader("Plan KPIs (rolling horizon, validated by the independent plan checker)")
show = [
    "feasible",
    "n_flights",
    "n_cancelled",
    "n_a_checks",
    "n_c_checks",
    "a_waste_fh",
    "tail_days_grounded",
    "availability",
    "block_h_per_tail_day",
    "tail_swaps",
    "cost_cancel",
    "cost_maintenance",
    "cost_swaps",
    "cost_total",
    "wall_s",
]
st.dataframe(kpis[[c for c in show if c in kpis]].T.astype(str), width="stretch")

if "optimised" in kpis.index or "robust" in kpis.index:
    with st.expander("MILP solve statistics per window"):
        st.dataframe(windows[windows["variant"] != "baseline"], width="stretch")

# ---- simulation ----------------------------------------------------------------------
st.subheader("Robustness under random delays and aircraft breakdowns")
st.pyplot(mc_distributions(mc, ["cancelled", "otp", "stability"]))
st.dataframe(
    mc.groupby("variant")[
        ["cancelled", "otp", "avg_arr_delay_min", "swapped_flights", "stability", "missed_checks"]
    ].mean(),
    width="stretch",
)

# ---- MCDA ----------------------------------------------------------------------------
st.subheader("Multi-criteria ranking (BWM weights + PROMETHEE II)")
if len(kpis) < 2:
    st.info("Select at least one MILP variant to compare plans.")
    st.stop()
m = cfg.mcda
crit = [Criterion(c.name, c.maximise, c.q, c.p) for c in m.criteria]
table = pd.DataFrame(
    {
        "cost": kpis["cost_total"],
        "availability": kpis["availability"],
        "stability": mc.groupby("variant")["stability"].mean(),
        "utilisation": kpis["block_h_per_tail_day"],
    }
).rename_axis("variant")

with st.expander("Decision-maker judgements (BWM)", expanded=False):
    names = [c.name for c in crit]
    col1, col2 = st.columns(2)
    best = col1.selectbox("Most important criterion", names, index=names.index(m.best))
    worst = col2.selectbox("Least important criterion", names, index=names.index(m.worst))
    bto, otw = {}, {}
    for n in names:
        a1, a2 = st.columns(2)
        bto[n] = a1.slider(
            f"{best} vs {n}",
            1,
            9,
            1 if n == best else int(m.best_to_others.get(n, 2)),
            key=f"b_{n}",
            disabled=n == best,
        )
        otw[n] = a2.slider(
            f"{n} vs {worst}",
            1,
            9,
            1 if n == worst else int(m.others_to_worst.get(n, 2)),
            key=f"w_{n}",
            disabled=n == worst,
        )
    bto[best], otw[worst] = 1, 1
    otw[best] = bto[worst]
try:
    bwm = bwm_weights(names, best, worst, bto, otw)
except ValueError as exc:
    st.error(f"BWM judgements are invalid: {exc}")
    st.stop()

c1, c2 = st.columns([1, 2])
c1.write("**Weights**")
c1.dataframe(pd.Series(bwm.weights, name="weight").round(3))
c1.caption(f"ξ = {bwm.xi:.4f}, consistency ratio = {bwm.consistency_ratio:.3f} (0 = consistent)")
c2.write("**Decision table and ranking**")
c2.dataframe(table.join(promethee_ii(table, crit, bwm.weights)), width="stretch")

st.pyplot(weight_sensitivity(one_at_a_time(table, crit, bwm.weights), bwm.weights))
st.write("**Rank acceptability** (share of 2,000 weight vectors drawn around the BWM weights)")
st.dataframe(
    dirichlet_rank_acceptability(table, crit, bwm.weights, n_samples=2000), width="stretch"
)
