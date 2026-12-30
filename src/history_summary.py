"""Paired summaries of standardised history scenarios."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "results"
RES = ROOT / "results"
t = pd.read_csv(RES / "history_scenario_trajectories.csv")
s = pd.read_csv(RES / "history_scenario_support.csv")
p = pd.read_csv(RES / "matched_off_180day_pairs.csv")
ids = set(p.patient_id)
assert len(ids) == 41 and len(s) == 41 and set(s.patient_id) == ids and s.supported.all()
assert set(t.patient_id) == ids and set(t.scenario) == {1, 2} and t.supported.all()
assert not t.duplicated(["patient_id", "scenario", "day"]).any()
assert all(set(g.day) == set(range(181)) for _, g in t.groupby(["patient_id", "scenario"]))
wide = t.pivot(index=["patient_id", "day"], columns="scenario", values=["rho", "A"])
wide.columns = [f"{col}_{'earlier' if scen == 1 else 'later'}" for col, scen in wide.columns]
wide = wide.reset_index()
wide["delta_rho_later_minus_earlier"] = wide.rho_later - wide.rho_earlier
wide["delta_A_later_minus_earlier"] = wide.A_later - wide.A_earlier
window = (
    wide[wide.day.between(150, 180)]
    .groupby("patient_id")
    .apply(
        lambda g: pd.Series(
            {
                "rho_earlier_150_180_mean": np.trapezoid(g.rho_earlier, g.day) / 30,
                "rho_later_150_180_mean": np.trapezoid(g.rho_later, g.day) / 30,
            }
        ),
        include_groups=False,
    )
)
window["delta_rho_150_180_mean"] = window.rho_later_150_180_mean - window.rho_earlier_150_180_mean
selected = wide[wide.day.isin([30, 60, 90, 120, 150, 180])].merge(
    window.reset_index(), on="patient_id", validate="many_to_one"
)
assert len(selected) == 41 * 6 and selected.groupby("day").patient_id.nunique().eq(41).all()
selected.to_csv(HERE / "history_41_patient_timepoints.csv", index=False, float_format="%.15g")
rows = []


def stats(day, measure, unit, x):
    x = pd.Series(x)
    assert len(x) == 41 and np.isfinite(x).all()
    return dict(
        day_or_window=day,
        measure=measure,
        unit=unit,
        n=41,
        median=x.median(),
        q1=x.quantile(0.25),
        q3=x.quantile(0.75),
        negative=int((x < 0).sum()),
        positive=int((x > 0).sum()),
        zero=int((x == 0).sum()),
    )


for day, g in selected.groupby("day"):
    rows.extend(
        [
            stats(day, "delta_rho", "nmol/L/day", g.delta_rho_later_minus_earlier),
            stats(day, "delta_A", "nmol/L", g.delta_A_later_minus_earlier),
        ]
    )
rows.append(
    stats("150–180 time average", "delta_rho", "nmol/L/day", window.delta_rho_150_180_mean)
)
summary = pd.DataFrame(rows)
summary.to_csv(HERE / "history_41_summary.csv", index=False, float_format="%.15g")
end = summary[(summary.day_or_window.astype(str) == "180") & (summary.measure == "delta_A")].iloc[
    0
]
assert (end.negative, end.positive, end.zero) == (34, 7, 0)
reported = json.loads((RES / "primary_analysis_summary.json").read_text(encoding="utf8"))[
    "scenario_delta_A"
]
assert (
    abs(end["median"] - reported["median"]) < 1e-10
    and abs(end.q1 - reported["q25"]) < 1e-10
    and abs(end.q3 - reported["q75"]) < 1e-10
)
# Verify every saved figure median and IQR against patient-level scenario data.
max_err = 0.0
for file, col in [("Fig5a.csv", "rho"), ("Fig5b.csv", "A")]:
    f = pd.read_csv(RES / "figure_data" / file)
    for row in f.itertuples(index=False):
        x = t[(t.scenario == (1 if row.series == "first" else 2)) & (t.day == row.x)][col]
        assert len(x) == 41 and row.n == 41
        max_err = max(
            max_err,
            abs(row.y - x.median()),
            abs(row.low - x.quantile(0.25)),
            abs(row.high - x.quantile(0.75)),
        )
assert max_err < 1e-10
endpoints = pd.read_csv(RES / "figure_data/Fig5c.csv").pivot(
    index="patient_id", columns="x", values="y"
)
ref = wide[wide.day == 180].set_index("patient_id")
assert np.max(abs((endpoints[2] - endpoints[1]) - ref.delta_A_later_minus_earlier)) < 1e-10
late = summary.iloc[-1]
