"""Evaluate actual MATLAB functions and compare against Python at 3601 points."""

from pathlib import Path
import sys, json, subprocess, time, uuid, os
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results/phase_onoff"
sys.path.insert(0, str(O))
from population_rate import population_rate


def run(use_existing=False):
    root = ROOT.as_posix().replace("'", "''")
    token = uuid.uuid4().hex
    tmp = O / f"crosscheck_{token}.csv"
    marker = O / f"crosscheck_{token}.done"
    cmd = (
        f"addpath('{root}/results/phase_onoff');s=(0:0.05:180)';on=population_rate('ON',s);off=population_rate('OFF',s);"
        "for invalid=[-1 181 NaN], rejected=false;try,population_rate('ON',invalid);catch,rejected=true;end;assert(rejected);end;"
        f"writetable(table(s,on,off),'{tmp.as_posix()}');fid=fopen('{marker.as_posix()}','w');assert(fid>0);fprintf(fid,'done');fclose(fid);"
    )
    completion = {"mode": "existing_file", "matlab_exit": "not_executed"}
    if not use_existing:
        with (ROOT / "logs/symbolic_crosslanguage.log").open("w", encoding="utf8") as log:
            proc = subprocess.Popen(
                ["matlab", "-batch", cmd],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            deadline = time.monotonic() + 60
            while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.2)
            if not marker.exists():
                if proc.poll() is None:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                            capture_output=True,
                            check=False,
                        )
                    else:
                        proc.kill()
                    proc.wait(timeout=10)
                raise RuntimeError(
                    "MATLAB cross-check did not write its completion marker; inspect symbolic_crosslanguage.log"
                )
            if not tmp.is_file() or tmp.stat().st_size == 0:
                raise RuntimeError("MATLAB completion marker exists without numerical output")
            try:
                proc.wait(timeout=10)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"MATLAB exited with error {proc.returncode} after writing output"
                    )
                exit_status = "normal"
            except subprocess.TimeoutExpired:
                # Terminate only the process tree spawned by this invocation, after its
                # completion marker confirms the MATLAB calculations.
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                        capture_output=True,
                        check=False,
                    )
                else:
                    proc.kill()
                proc.wait(timeout=10)
                exit_status = "process_tree_stopped_after_completed_calculation"
                log.write(
                    "\nMATLAB wrote completed results but did not exit in 10 s; this invocation process tree was stopped.\n"
                )
            os.replace(tmp, O / "symbolic_matlab_check.csv")
            marker.unlink()
            completion = {
                "mode": "fresh_matlab",
                "matlab_exit": exit_status,
                "matlab_domain_rejection_checked": True,
            }
    data = pd.read_csv(O / "symbolic_matlab_check.csv")
    out = {}
    for phase in ["ON", "OFF"]:
        error = np.abs(population_rate(phase, data.s.to_numpy()) - data[phase.lower()].to_numpy())
        out[phase] = {"n": len(data), "max_absolute_error": float(error.max())}
        if error.max() > 1e-11:
            raise RuntimeError("MATLAB/Python discrepancy in " + phase)
    for invalid in (-1.0, 181.0, float("nan")):
        try:
            population_rate("ON", invalid)
        except ValueError:
            pass
        else:
            raise RuntimeError("Python function accepted out-of-domain input")
    out["execution"] = completion
    (O / "symbolic_crosslanguage_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf8"
    )
    return out


if __name__ == "__main__":
    print(run("--existing" in sys.argv))
