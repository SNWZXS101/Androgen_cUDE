"""Patient-level errors on the held-out second OFF interval."""

from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/robustness_and_benchmarks"
KINDS = ("joint", "a_only", "simple")
manifest = pd.read_csv(OUT / "heldout_split_manifest.csv").set_index("patient_id")
assert (
    len(manifest) == 66
    and manifest.index.is_unique
    and (manifest.rule == "matched_second_off").sum() == 41
)
frames = []
paths = []
for kind in KINDS:
    final = OUT / f"heldout_{kind}_final.pt"
    progress = OUT / f"heldout_{kind}_progress.pt"
    prediction = OUT / f"heldout_{kind}_independent_predictions.csv"
    metric = OUT / f"heldout_{kind}_patient_metrics.csv"
    for path in (final, progress, prediction, metric):
        if not path.is_file():
            raise FileNotFoundError(
                "Not all actual training and independent evaluation outputs exist: " + str(path)
            )
        paths.append(path)
    ck = torch.load(final, map_location="cpu", weights_only=False)
    pg = torch.load(progress, map_location="cpu", weights_only=False)
    assert (
        ck["kind"] == kind
        and ck["epochs_budget"] == 2000
        and ck["seed"] == 20261105
        and pg["epoch"] == 2000
    )
    df = pd.read_csv(prediction)
    mt = pd.read_csv(metric)
    assert (df.model == kind).all() and set(df.split) <= {"training", "heldout"}
    test = df[df.split == "heldout"].copy()
    assert not test.duplicated(["patient_id", "time", "channel"]).any()
    test = test.join(manifest[["cut_day", "rule"]], on="patient_id", rsuffix="_manifest")
    assert (test.rule == "matched_second_off").all() and (
        abs(test.cut_day - test.cut_day_manifest) < 1e-9
    ).all()
    assert ((test.time > test.cut_day_manifest) & (test.time <= test.cut_day_manifest + 180)).all()
    assert not ((test.channel == "PSA") & (kind == "a_only")).any()
    for (pid, ch), g in test.groupby(["patient_id", "channel"]):
        expected = mt[(mt.patient_id == pid) & (mt.channel == ch) & (mt.split == "heldout")]
        assert len(expected) == 1 and int(expected.iloc[0]["n"]) == len(g)
        offset = 0.3 if ch == "A" else 0.1
        mae = np.mean(abs(g.predicted - g.observed))
        logmae = np.mean(abs(np.log(g.predicted + offset) - np.log(g.observed + offset)))
        assert np.isfinite([mae, logmae]).all()
        assert np.allclose(
            [mae, logmae], [expected.iloc[0].MAE, expected.iloc[0].log_MAE], atol=1e-10, rtol=0
        )
    frames.append((kind, test, mt))


# The same observed values and dates must be scored across models for each channel.
def observations(df, ch):
    x = (
        df[df.channel == ch][["patient_id", "time", "observed"]]
        .sort_values(["patient_id", "time"])
        .reset_index(drop=True)
    )
    return x


ref = frames[0][1]
for kind, test, _ in frames[1:]:
    for ch in ["A"] if kind == "a_only" else ["A", "PSA"]:
        a, b = observations(ref, ch), observations(test, ch)
        assert len(a) == len(b) and a[["patient_id", "time"]].equals(b[["patient_id", "time"]])
        assert np.allclose(a.observed, b.observed, atol=0, rtol=0)

rows = []
for kind, test, mt in frames:
    for ch in ["A"] if kind == "a_only" else ["A", "PSA"]:
        g = mt[(mt.split == "heldout") & (mt.channel == ch)]
        if g.empty:
            raise RuntimeError(
                f"No heldout observations for {kind}/{ch}; report the absence before aggregation."
            )
        rows.append(
            {
                "model": kind,
                "channel": ch,
                "n_patients": len(g),
                "n_observations": int(g["n"].sum()),
                **{
                    f"{metric}_{name}": float(g[metric].quantile(q))
                    for metric in ["MAE", "log_MAE"]
                    for name, q in [("median", 0.5), ("q1", 0.25), ("q3", 0.75)]
                },
            }
        )
summary = pd.DataFrame(rows)
combined = pd.concat(
    [df.drop(columns=["cut_day_manifest", "rule"]) for _, df, _ in frames], ignore_index=True
)
for df, name in [
    (summary, "heldout_summary.csv"),
    (combined, "heldout_second_off_predictions.csv"),
]:
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(OUT / "heldout_summary_sources.json").write_text(
    json.dumps(hashes, indent=2) + "\n", encoding="utf8"
)
print(summary.to_string(index=False))
