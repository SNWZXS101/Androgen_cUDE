"""LaTeX assembly of the cohort atlas from MATLAB panels."""

import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def atlas():
    patients = (
        pd.read_csv(ROOT / "results/primary_patient_parameters.csv")
        .patient_id.astype(int)
        .sort_values()
        .tolist()
    )
    assert len(patients) == 66
    lines = [
        r"\documentclass{article}",
        r"\usepackage[margin=0.6in]{geometry}",
        r"\usepackage{graphicx}",
        r"\begin{document}",
    ]
    for pid in patients:
        lines.extend(
            [
                r"\begin{center}\section*{Patient " + str(pid) + r"}",
                r"\includegraphics[width=.98\linewidth,height=.40\textheight,keepaspectratio]{../figures/primary/png/patient_"
                + f"{pid:03d}"
                + r"_androgen.png}",
                r"\par\medskip",
                r"\includegraphics[width=.98\linewidth,height=.40\textheight,keepaspectratio]{../figures/primary/png/patient_"
                + f"{pid:03d}"
                + r"_PSA.png}",
                r"\end{center}\clearpage",
            ]
        )
    lines.append(r"\end{document}")
    (ROOT / "manuscript/FigS1.tex").write_text("\n".join(lines), encoding="utf8")
    pd.DataFrame({"patient_id": patients, "page": range(1, 67)}).to_csv(
        ROOT / "results/FigS1_patient_page_index.csv", index=False
    )
    with (ROOT / "logs/FigS1_compile.log").open("w", encoding="utf8") as f:
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "FigS1.tex"],
            cwd=ROOT / "manuscript",
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=1200,
            check=True,
        )
    return {"patients": len(patients), "pdf": "manuscript/FigS1.pdf"}
