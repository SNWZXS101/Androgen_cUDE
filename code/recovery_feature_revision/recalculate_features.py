"""Onset and late-source contrasts across the fixed set of 41 OFF pairs."""

from pathlib import Path
import pandas as pd, numpy as np, hashlib, json

R = Path(__file__).resolve().parents[2]
out = R / "results/recovery_feature_revision"
out.mkdir(exist_ok=True, parents=True)
phase = R / "results/phase_onoff"
bench = R / "results/robustness_and_benchmarks"
window = pd.read_csv(phase / "phase_pair_changes.csv")
man = pd.read_csv(phase / "phase_episode_manifest.csv").set_index("window_id")
raw = pd.read_csv(phase / "phase_rate_long.csv")
assert len(window) == 41 and window.patient_id.nunique() == 41
rows = []


def calc(t, y, st):
    def avg(a, b):
        v = np.unique(np.r_[a, t[(t > a) & (t < b)], b])
        return np.trapezoid(np.interp(v, t, y), v) / (b - a)

    assert np.min(t) <= st and np.max(t) >= st + 180
    return np.interp(st, t, y), avg(st + 150, st + 180), avg(st, st + 3), avg(st, st + 7)


models = {
    "formal": None,
    **{
        f"lambda_{v}": f"joint_lambda_{v}_seed_20261105"
        for v in ["0.032", "0.048", "0.064", "0.080", "0.096"]
    },
    "A-only": "aonly_lambda_0.064_seed_20261105",
    "linear": "linear_lambda_0.064_seed_20261105",
    **{
        f"lambda_{v}_seed2": f"joint_lambda_{v}_seed_20261106" for v in ["0.032", "0.064", "0.096"]
    },
}
for model, folder in models.items():
    for p in window.itertuples(index=False):
        vals = []
        for wid in [p.first_window, p.second_window]:
            start = float(man.loc[wid, "start_time"])
            if folder is None:
                g = raw[raw.window_id == wid].sort_values("elapsed_day")
                t = g.elapsed_day.to_numpy(float)
                y = g.rho.to_numpy(float)
                st = 0.0
            else:
                g = pd.read_csv(
                    bench / folder / f"patient_{p.patient_id:03d}_trajectory.csv"
                ).sort_values("time")
                t = g.time.to_numpy(float)
                y = g.rho.to_numpy(float)
                st = start
            vals.append(calc(t, y, st))
        a, b = vals
        d0 = b[0] - a[0]
        dl = b[1] - a[1]
        di = dl - d0
        rows.append(
            dict(
                model=model,
                patient_id=p.patient_id,
                window1=p.first_window,
                window2=p.second_window,
                start1=a[0],
                start2=b[0],
                late1=a[1],
                late2=b[1],
                delta_start=d0,
                delta_late=dl,
                delta_increment=di,
                delta_onset_mean_0_3=b[2] - a[2],
                delta_onset_mean_0_7=b[3] - a[3],
                nonlower_onset_lower_late=bool(d0 >= 0 and dl < 0),
                smaller_increment=bool(di < 0),
            )
        )
# Existing analytical OFF approximation, compared with the neural source; not a new model fit.
curve = pd.read_csv(R / "results/individual_phase_source/individual_source_curves.csv")
for p in window.itertuples(index=False):
    vals = []
    for wid in [p.first_window, p.second_window]:
        g = curve[curve.episode_id == wid].sort_values("t")
        vals.append(calc(g.t.to_numpy(float), g.rho_approx.to_numpy(float), 0.0))
    a, b = vals
    d0 = b[0] - a[0]
    dl = b[1] - a[1]
    di = dl - d0
    rows.append(
        dict(
            model="analytical",
            patient_id=p.patient_id,
            window1=p.first_window,
            window2=p.second_window,
            start1=a[0],
            start2=b[0],
            late1=a[1],
            late2=b[1],
            delta_start=d0,
            delta_late=dl,
            delta_increment=di,
            delta_onset_mean_0_3=b[2] - a[2],
            delta_onset_mean_0_7=b[3] - a[3],
            nonlower_onset_lower_late=bool(d0 >= 0 and dl < 0),
            smaller_increment=bool(di < 0),
        )
    )
df = pd.DataFrame(rows)
df.to_csv(out / "recovery_features_patient.csv", index=False)
base = df[df.model == "formal"].set_index("patient_id")
summary = []
for model, g in df.groupby("model", sort=False):
    g = g.set_index("patient_id").loc[base.index]
    b = base.loc[g.index]
    vals = {}
    for col in ["delta_start", "delta_late", "delta_increment"]:
        v = g[col]
        vals.update(
            {
                col + "_median": v.median(),
                col + "_q1": v.quantile(0.25),
                col + "_q3": v.quantile(0.75),
            }
        )
    same = g.nonlower_onset_lower_late == b.nonlower_onset_lower_late
    vals.update(
        dict(
            model=model,
            n=len(g),
            start_nonnegative=int((g.delta_start >= 0).sum()),
            late_negative=int((g.delta_late < 0).sum()),
            increment_negative=int(g.smaller_increment.sum()),
            quadrant_right_lower=int(g.nonlower_onset_lower_late.sum()),
            quadrant_left_lower=int(((g.delta_start < 0) & (g.delta_late < 0)).sum()),
            quadrant_right_upper=int(((g.delta_start >= 0) & (g.delta_late >= 0)).sum()),
            quadrant_left_upper=int(((g.delta_start < 0) & (g.delta_late >= 0)).sum()),
            classification_same=int(same.sum()),
            classification_overlap=int(
                (g.nonlower_onset_lower_late & b.nonlower_onset_lower_late).sum()
            ),
            increment_direction_same=int((g.smaller_increment == b.smaller_increment).sum()),
            late_direction_same=int(((g.delta_late < 0) == (b.delta_late < 0)).sum()),
            start_direction_same=int(((g.delta_start >= 0) == (b.delta_start >= 0)).sum()),
        )
    )
    for tol in [0, 0.005, 0.01, 0.02]:
        vals[f"boundary_tolerance_{tol:g}"] = int(
            ((g.delta_start >= -tol) & (g.delta_late < 0)).sum()
        )
        vals[f"near_zero_abs_{tol:g}"] = int((g.delta_start.abs() <= tol).sum())
    for n in [3, 7]:
        vals[f"onset_mean_{n}d_group"] = int(
            ((g[f"delta_onset_mean_0_{n}"] >= 0) & (g.delta_late < 0)).sum()
        )
    summary.append(vals)
s = pd.DataFrame(summary)
s.to_csv(out / "recovery_features_summary.csv", index=False)
g = base[base.nonlower_onset_lower_late]
sub = {
    c: dict(
        median=float(g[c].median()), q1=float(g[c].quantile(0.25)), q3=float(g[c].quantile(0.75))
    )
    for c in ["delta_start", "delta_late", "delta_increment"]
}
(out / "baseline_23_summary.json").write_text(json.dumps(sub, indent=2), encoding="utf8")
prior = (
    pd.read_csv(R / "results/individual_phase_source/paired_off_features.csv")
    .set_index("patient_id")
    .loc[base.index]
)
consistency = {
    c: float(np.max(np.abs(base[col] - prior[prior_col])))
    for c, col, prior_col in [
        ("start", "delta_start", "delta_start_neural"),
        ("late", "delta_late", "delta_late_neural"),
        ("increment", "delta_increment", "delta_increase_neural"),
    ]
}
provenance = {
    "source_hashes": {
        str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            phase / "phase_rate_long.csv",
            phase / "phase_pair_changes.csv",
            phase / "phase_episode_manifest.csv",
            R / "results/individual_phase_source/individual_source_curves.csv",
        ]
    },
    "notes": "Absolute time stored DOP853 output, source rho linear interpolation at boundaries with native nonuniform saved grid then trapezoid integration, not additional fitting or training; boundaries exact or interpolated. Base formal directly uses phase_rate_long.csv. 0–3/0–7 are onset-definition alternatives, not correction for unknown switching. For tolerance -eps <= x <0 classified as nonlower only as numerical sensitivity, not clinical threshold.",
    "baseline_prior_max_abs_differences": consistency,
}
(out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf8")
print(
    s[
        [
            "model",
            "start_nonnegative",
            "late_negative",
            "increment_negative",
            "quadrant_right_lower",
            "classification_same",
            "delta_start_median",
            "delta_late_median",
            "delta_increment_median",
        ]
    ].to_string(index=False)
)
print("23 subset", sub)
print("consistency", consistency)
# All benchmark trajectories used by this reconstruction, one row per model/patient.
manifest = []
for model, folder in models.items():
    if folder is None:
        continue
    for pid in sorted(window.patient_id):
        path = bench / folder / f"patient_{pid:03d}_trajectory.csv"
        manifest.append(
            dict(
                model=model,
                patient_id=pid,
                path=str(path.relative_to(R)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
pd.DataFrame(manifest).to_csv(out / "source_trajectory_manifest.csv", index=False)
# Audit whether window boundary values coincide with saved DOP853 integration grid points.
checks = []
for model, folder in models.items():
    if folder is None:
        continue
    for p in window.itertuples(index=False):
        path = bench / folder / f"patient_{p.patient_id:03d}_trajectory.csv"
        t = pd.read_csv(path, usecols=["time"]).time.to_numpy(float)
        for wid in [p.first_window, p.second_window]:
            st = float(man.loc[wid, "start_time"])
            for day in [0, 150, 180]:
                z = st + day
                checks.append(
                    dict(
                        model=model,
                        patient_id=p.patient_id,
                        window_id=wid,
                        elapsed_day=day,
                        absolute_time=z,
                        exact_grid=bool(np.any(np.isclose(t, z, rtol=0, atol=1e-10))),
                        nearest_grid_distance=float(np.min(np.abs(t - z))),
                    )
                )
pd.DataFrame(checks).to_csv(out / "boundary_grid_audit.csv", index=False)
ck = []
for model, folder in models.items():
    if folder is None:
        path = R / "models/sixstate/final.pt"
    else:
        path = bench / (folder + "_best.pt")
    ck.append(
        dict(
            model=model,
            path=str(path.relative_to(R)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    )
pd.DataFrame(ck).to_csv(out / "checkpoint_manifest.csv", index=False)
