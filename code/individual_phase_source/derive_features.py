"""Paired OFF source levels, increments and window-relative timing."""

from pathlib import Path
import numpy as np, pandas as pd

B = Path(__file__).resolve().parents[2]
R = B / "results" / "individual_phase_source"
R.mkdir(parents=True, exist_ok=True)
cur = pd.read_csv(R / "individual_source_curves.csv")
manifest = pd.read_csv(B / "results/phase_onoff/phase_episode_manifest.csv")
phase = pd.read_csv(
    B / "results/phase_onoff/phase_rate_long.csv",
    usecols=["patient_id", "window_id", "elapsed_day", "C"],
)
phase = phase[phase.elapsed_day == 0].drop_duplicates(["patient_id", "window_id"])
segments = pd.read_csv(B / "results/sixstate_audit/treatment_segments.csv")
pairs = pd.read_csv(B / "results/phase_onoff/phase_pair_changes.csv")
obs = pd.read_csv(B / "results/matched_off_180day_pairs.csv")
assert len(pairs) == 41 and pairs.patient_id.nunique() == 41
if "episode_id" not in cur:
    raise ValueError("Missing episode_id")
manifest = manifest.merge(phase, on=["patient_id", "window_id"], how="left", validate="one_to_one")


def integ_avg(t, v):
    take = (t >= 150) & (t <= 180)
    assert np.isclose(t[take][0], 150) and np.isclose(t[take][-1], 180)
    return np.trapz(v[take], t[take]) / 30


def recovery(t, v):
    late = integ_avg(t, v)
    diff = late - v[0]
    if abs(diff) < 0.02:
        return np.nan, "flat_lt_0.02"
    if diff <= 0:
        return np.nan, "not_rising"
    target = v[0] + diff / 2
    sign = v - target
    cross = np.flatnonzero((sign[:-1] < 0) & (sign[1:] >= 0))
    if len(cross) != 1:
        return np.nan, "multiple_or_missing_crossings"
    # Cumulative reversals below 0.02 nmol/L/day are within the numerical tolerance.
    reversals = np.maximum.accumulate(v) - v
    if np.max(reversals) > 0.02:
        return np.nan, "nonmonotone_reversal_gt_0.02"
    k = cross[0]
    return float(t[k] + (target - v[k]) * (t[k + 1] - t[k]) / (v[k + 1] - v[k])), "ok"


rows = []
for (pid, wid), v in cur.groupby(["patient_id", "episode_id"], sort=False):
    v = v.sort_values("t")
    t = v.t.to_numpy(float)
    if len(t) < 2 or not (np.isclose(t[0], 0) and np.isclose(t[-1], 180)):
        raise ValueError((pid, wid, "grid"))
    m = manifest[(manifest.patient_id == pid) & (manifest.window_id == wid)]
    if len(m) != 1:
        raise ValueError((pid, wid, "manifest"))
    m = m.iloc[0]
    end = float(m.start_time)
    s = segments[(segments.patient_id == pid) & (segments.used_for_model == 1)]
    on = float(
        np.maximum(
            0, np.minimum(s.end_time.to_numpy(float), end) - np.maximum(s.time.to_numpy(float), 0)
        )[s.u.to_numpy() == 1].sum()
    )
    out = {
        "patient_id": pid,
        "episode_id": wid,
        "phase": m.phase,
        "start_time_day": end,
        "start_date": m.start_date,
        "recorded_ON_days_prior": on,
        "C_at_start": m.C,
    }
    for variant, col in [("neural", "rho_neural"), ("approx", "rho_approx")]:
        x = v[col].to_numpy(float)
        late = integ_avg(t, x)
        half, reason = recovery(t, x) if m.phase == "OFF" else (np.nan, "ON_not_applicable")
        if variant == "approx" and m.phase == "OFF" and out["half_status_neural"] != "ok":
            half, reason = np.nan, "neural_" + out["half_status_neural"]
        out.update(
            {
                f"start_{variant}": x[0],
                f"late_{variant}": late,
                f"increase_{variant}": late - x[0],
                f"half_time_{variant}": half,
                f"half_status_{variant}": reason,
            }
        )
    rows.append(out)
f = pd.DataFrame(rows)
f.to_csv(R / "episode_features.csv", index=False)
o = []
for p in pairs.itertuples(index=False):
    a = f[(f.patient_id == p.patient_id) & (f.episode_id == p.first_window)]
    b = f[(f.patient_id == p.patient_id) & (f.episode_id == p.second_window)]
    if len(a) != 1 or len(b) != 1:
        raise ValueError((p.patient_id, p.first_window, p.second_window, "missing"))
    a = a.iloc[0]
    b = b.iloc[0]
    row = {
        "patient_id": p.patient_id,
        "first_window": p.first_window,
        "second_window": p.second_window,
    }
    for name in [
        "start_neural",
        "late_neural",
        "increase_neural",
        "half_time_neural",
        "half_status_neural",
        "start_approx",
        "late_approx",
        "increase_approx",
        "half_time_approx",
        "half_status_approx",
        "recorded_ON_days_prior",
        "C_at_start",
    ]:
        row["first_" + name] = a[name]
        row["second_" + name] = b[name]
        if not name.startswith("half_status"):
            row["delta_" + name] = b[name] - a[name]
    o.append(row)
pdta = pd.DataFrame(o).merge(
    obs[["patient_id", "A1_150_180", "A2_150_180", "delta_A_obs", "paired_A_available"]],
    on="patient_id",
    validate="one_to_one",
)
assert len(pdta) == 41
pdta.to_csv(R / "paired_off_features.csv", index=False)
for c in [
    "delta_late_approx",
    "delta_increase_approx",
    "delta_late_neural",
    "delta_increase_neural",
    "delta_recorded_ON_days_prior",
    "delta_C_at_start",
]:
    x = pdta[c].dropna()
    print(
        c,
        "n",
        len(x),
        "median/q1/q3",
        x.quantile([0.5, 0.25, 0.75]).to_list(),
        "neg/pos/zero",
        int((x < 0).sum()),
        int((x > 0).sum()),
        int((x == 0).sum()),
    )
print("paired_A_available", int(pdta.paired_A_available.sum()))
print("half OFF", f[f.phase == "OFF"].half_status_approx.value_counts().to_dict())
