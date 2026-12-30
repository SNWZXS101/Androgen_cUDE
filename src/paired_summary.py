"""Within-person comparison of estimated source and late testosterone changes."""

from pathlib import Path
import numpy as np, pandas as pd, json

ROOT = Path(__file__).resolve().parents[1]
p = pd.read_csv(ROOT / "results/matched_off_180day_pairs.csv")
pc = pd.read_csv(ROOT / "results/phase_onoff/phase_pair_changes.csv")
c = pd.read_csv(ROOT / "results/phase_onoff/phase_18patient_observed_correspondence.csv")
obs = pd.read_csv(ROOT / "results/observed_androgen_150_180day.csv")
q = p[p.paired_A_available].copy()
assert (
    len(p) == 41
    and len(q) == 18
    and p.patient_id.is_unique
    and set(p.patient_id) == set(pc.patient_id)
)
assert np.allclose(p.delta_R, p.R2_180 - p.R1_180)
assert np.allclose(q.delta_A_obs, q.A2_150_180 - q.A1_150_180)
observed = (
    obs[obs.off_number.isin([1, 2])]
    .groupby(["patient_id", "off_number"])
    .androgen.median()
    .unstack()
)
assert np.allclose(observed.loc[q.patient_id, 1], q.A1_150_180)
assert np.allclose(observed.loc[q.patient_id, 2], q.A2_150_180)
assert set(c.patient_id) == set(q.patient_id)
x = q.delta_R.to_numpy()
y = q.delta_A_obs.to_numpy()
beta = np.polyfit(x, y, 1)
r2 = 1 - ((y - np.polyval(beta, x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
down = lambda a: int((a < 0).sum())
up = lambda a: int((a > 0).sum())
bothdown = int(((x < 0) & (y < 0)).sum())
bothup = int(((x > 0) & (y > 0)).sum())
assert (
    down(p.delta_R),
    up(p.delta_R),
    down(q.delta_A_obs),
    up(q.delta_A_obs),
    bothdown,
    bothup,
) == (32, 9, 17, 1, 15, 1)
assert down(pc.delta_amplitude) == down(pc.delta_late) == 34
assert int(c.delta_amplitude_same_direction.sum()) == int(c.delta_late_same_direction.sum()) == 16
summary = dict(
    n_source=len(p),
    n_observed=len(q),
    lower_mean_source=down(p.delta_R),
    lower_late_testosterone=down(q.delta_A_obs),
    both_lower=bothdown,
    both_higher=bothup,
    slope=float(beta[0]),
    intercept=float(beta[1]),
    r_squared=float(r2),
)
(ROOT / "results/paired_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n", encoding="utf8"
)
print(json.dumps(summary))
