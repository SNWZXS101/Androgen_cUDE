"""Parse the Bruchovsky trial records and construct the analysis cohort."""

import csv, collections, datetime as dt, hashlib, json, math, re, zipfile
import pandas as pd


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(root, run):
    out = run / "sixstate_audit"
    out.mkdir(parents=True, exist_ok=True)
    source = root / "data/raw/bruchovsky_S3_parameters.csv"
    with source.open(encoding="utf-8-sig", newline="") as f:
        target = {int(r["ID"]) for r in csv.DictReader(f)}
    pd.DataFrame(
        {
            "patient_id": sorted(target),
            "source": ["Phan et al., Supplementary Table S3, identifier column"] * len(target),
        }
    ).to_csv(out / "patient_reference_ids.csv", index=False)
    zip_path = root / "data/raw/dataTanaka.zip"
    raw = []
    manifest = []
    with zipfile.ZipFile(zip_path) as z:
        if z.testzip() is not None:
            raise ValueError("archive CRC failure")
        for info in z.infolist():
            b = z.read(info.filename)
            manifest.append(
                {
                    "member": info.filename,
                    "size_bytes": info.file_size,
                    "crc32": f"{info.CRC:08x}",
                    "sha256": sha(b),
                    "is_directory": info.is_dir(),
                }
            )
            if not re.fullmatch(r"dataTanaka/Bruchovsky_et_al/patient\d+\.txt", info.filename):
                continue
            for n, line in enumerate(b.decode("utf-8-sig").splitlines(), 1):
                v = next(csv.reader([line]))
                if len(v) != 10:
                    raise ValueError(f"wrong columns {info.filename}:{n}")

                def number(x):
                    if not x.strip():
                        return None
                    a = float(x)
                    if not math.isfinite(a) or a < 0:
                        raise ValueError(f"invalid value {info.filename}:{n}")
                    return a

                stamp = dt.datetime.strptime(v[1].strip(), "%Y/%m/%d %H:%M:%S")
                u = v[7].strip()
                if u not in ("0", "1"):
                    raise ValueError(f"invalid ON/OFF {info.filename}:{n}")
                raw.append(
                    {
                        "patient_id": int(v[0]),
                        "date": stamp.date().isoformat(),
                        "raw_datetime": v[1],
                        "psa": number(v[4]),
                        "androgen": number(v[5]),
                        "u": int(u),
                        "cycle": v[6],
                        "source_file": info.filename,
                        "source_row": n,
                        "raw_text": line,
                    }
                )
        (out / "source_readme.txt").write_bytes(z.read("dataTanaka/readme.txt"))
    pd.DataFrame(manifest).to_csv(out / "raw_manifest.csv", index=False)
    pd.DataFrame(raw).to_csv(out / "raw_rows.csv", index=False)
    seen = {r["patient_id"] for r in raw}
    events = []
    conf = []
    groups = collections.defaultdict(list)
    for r in raw:
        if r["patient_id"] in target:
            groups[(r["patient_id"], r["date"])].append(r)
    for (pid, date), rows in sorted(groups.items()):
        rows.sort(key=lambda r: (r["source_file"], r["source_row"]))
        e = {
            "patient_id": pid,
            "date": date,
            "u": rows[-1]["u"],
            "cycle": rows[-1]["cycle"],
            "source_file": rows[-1]["source_file"],
            "source_row": rows[-1]["source_row"],
            "source_rows": ";".join(str(x["source_row"]) for x in rows),
            "raw_u_values": ";".join(str(x["u"]) for x in rows),
        }
        for key in ["psa", "androgen"]:
            values = sorted({x[key] for x in rows if x[key] is not None})
            if len(values) > 1:
                conf.append(
                    {
                        "patient_id": pid,
                        "date": date,
                        "channel": key,
                        "values": str(values),
                        "source_rows": e["source_rows"],
                    }
                )
                e[key] = None
            else:
                e[key] = values[0] if values else None
        events.append(e)
    frame = pd.DataFrame(events)
    inclusions = []
    outrows = []
    segments = []
    for pid in sorted(target | seen):
        g = frame[frame.patient_id == pid].copy() if pid in target else pd.DataFrame()
        starts = g[(g.psa > 0) & (g.androgen > 0)] if len(g) else g
        eligible = len(starts) > 0
        t0 = starts.date.iloc[0] if eligible else None
        reason = (
            "included"
            if eligible
            else (
                "not_target"
                if pid not in target
                else ("no_archive_record" if pid not in seen else "no_positive_paired_baseline")
            )
        )
        inclusions.append(
            {
                "patient_id": pid,
                "target": pid in target,
                "archive_present": pid in seen,
                "eligible": eligible,
                "reason": reason,
                "baseline_date": t0,
            }
        )
        if not eligible:
            continue
        start = dt.date.fromisoformat(t0)
        g["time"] = [(dt.date.fromisoformat(x) - start).days for x in g.date]
        g["used_for_model"] = (g.time >= 0).astype(int)
        outrows.extend(g.to_dict("records"))
        x = g[g.used_for_model == 1].copy()
        change = x[x.u.ne(x.u.shift())].copy()
        change["end_time"] = change.time.shift(-1).fillna(x.time.max())
        segments.extend(change.to_dict("records"))
    e = pd.DataFrame(outrows)
    e.to_csv(out / "canonical_events.csv", index=False)
    pd.DataFrame(conf, columns=["patient_id", "date", "channel", "values", "source_rows"]).to_csv(
        out / "conflicts.csv", index=False
    )
    pd.DataFrame(inclusions).to_csv(out / "patient_inclusion.csv", index=False)
    pd.DataFrame(segments).to_csv(out / "treatment_segments.csv", index=False)
    for key, name in [("androgen", "A"), ("psa", "PSA")]:
        q = e[(e.used_for_model == 1) & e[key].notna()].copy()
        q["value"] = q[key]
        q.to_csv(out / f"observations_{name}.csv", index=False)
    valid = e[e.used_for_model == 1]
    maximum = valid.androgen.max()
    mr = valid[valid.androgen == maximum].iloc[0]
    summary = {
        "target_ids": len(target),
        "archive_ids": len(seen),
        "eligible": int(sum(x["eligible"] for x in inclusions)),
        "missing_target_ids": sorted(target - seen),
        "extra_ids": sorted(seen - target),
        "raw_target_rows": sum(r["patient_id"] in target for r in raw),
        "canonical_events": len(e),
        "A_observations": int(valid.androgen.notna().sum()),
        "PSA_observations": int(valid.psa.notna().sum()),
        "same_day_conflicts": len(conf),
        "maximum_A": float(maximum),
        "maximum_A_patient": int(mr.patient_id),
        "maximum_A_date": str(mr.date),
        "archive_sha256": sha(zip_path.read_bytes()),
        "id_source_sha256": sha(source.read_bytes()),
        "input_state": "right-continuous recorded-state proxy",
        "cohort_policy": "all eligible target patients, no split",
        "Moffitt": "present but excluded by protocol",
        "unit_provenance": "Archive README identifies PSA/testosterone columns but does not state units; nmol/L and ng/mL are adopted from protocol and cited clinical publication.",
    }
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
