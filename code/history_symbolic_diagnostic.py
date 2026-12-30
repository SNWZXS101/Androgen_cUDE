"""Within-patient OFF contrasts for recorded and standardised treatment histories."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "results"
phase = pd.read_csv(
    ROOT / "results/phase_onoff/phase_rate_long.csv",
    usecols=["patient_id", "window_id", "elapsed_day", "rho"],
)
pairs = pd.read_csv(ROOT / "results/phase_onoff/phase_pair_changes.csv")
matched = pd.read_csv(ROOT / "results/matched_off_180day_pairs.csv")
scenario = pd.read_csv(ROOT / "results/history_scenario_trajectories.csv")
assert len(pairs) == len(matched) == 41
assert set(pairs.patient_id) == set(matched.patient_id)

records = []
grouped = {
    (int(pid), wid): g.sort_values("elapsed_day")
    for (pid, wid), g in phase.groupby(["patient_id", "window_id"])
}
for p in pairs.itertuples(index=False):
    first = grouped[(p.patient_id, p.first_window)]
    second = grouped[(p.patient_id, p.second_window)]
    assert first.elapsed_day.min() <= 0 and first.elapsed_day.max() >= 180
    assert second.elapsed_day.min() <= 0 and second.elapsed_day.max() >= 180
    days = np.arange(181)
    a = np.interp(days, first.elapsed_day, first.rho)
    b = np.interp(days, second.elapsed_day, second.rho)
    records.extend(zip(np.full(len(days), p.patient_id), days, a, b))
observed = pd.DataFrame(records, columns=["patient_id", "day", "first_rho", "second_rho"])
observed["delta_rho"] = observed.second_rho - observed.first_rho
integral = observed.groupby("patient_id").apply(
    lambda g: np.trapezoid(g.delta_rho, g.day) / 180, include_groups=False
)
saved = matched.set_index("patient_id").delta_R
max_diff = float((integral - saved).abs().max())
assert max_diff < 1e-10, max_diff

mod = scenario[scenario.patient_id.isin(pairs.patient_id) & scenario.day.between(0, 180)]
wide = mod.pivot(index=["patient_id", "day"], columns="scenario", values="rho").reset_index()
assert set(wide.columns).issuperset({1, 2}) and len(wide) == 41 * 181
wide = wide.rename(columns={1: "earlier_rho", 2: "later_rho"})
wide["delta_rho"] = wide.later_rho - wide.earlier_rho
observed.to_csv(HERE / "history_actual_off_delta_by_patient.csv", index=False)
wide.to_csv(HERE / "history_standardized_delta_by_patient.csv", index=False)

rows = []
for label, table in [("actual_recorded_OFF", observed), ("standardized_model_history", wide)]:
    for day in (0, 30, 90, 150, 180):
        x = table.loc[table.day == day, "delta_rho"]
        assert len(x) == 41 and np.isfinite(x).all()
        rows.append(
            dict(
                comparison=label,
                day=day,
                n=len(x),
                lower=int((x < 0).sum()),
                higher=int((x > 0).sum()),
                median=float(x.median()),
                q1=float(x.quantile(0.25)),
                q3=float(x.quantile(0.75)),
            )
        )
summary = pd.DataFrame(rows)
summary.to_csv(HERE / "history_delta_summary.csv", index=False)
x = observed.loc[observed.day == 90].set_index("patient_id").delta_rho
loo = abs(x.mean() - (x.sum() - x) / (len(x) - 1))
checks = {
    "patient_count": len(x),
    "actual_off_window_mean_max_abs_difference": max_diff,
    "day90_mean_difference": float(x.mean()),
    "day90_max_leave_one_out_change": float(loo.max()),
    "day90_max_leave_one_out_patient": int(loo.idxmax()),
    "units": "nmol/L/day",
    "interpretation": "descriptive, not independent evidence",
}
(HERE / "history_diagnostic_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf8")
print(summary.to_string(index=False))
