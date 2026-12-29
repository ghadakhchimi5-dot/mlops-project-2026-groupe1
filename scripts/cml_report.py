"""Build the Markdown report posted by CML on pull requests.

Usage: ``python scripts/cml_report.py [--reports reports] [--output cml_report.md]``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

METRICS = ("average_precision", "roc_auc", "recall_at_k", "precision_at_k", "brier")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _table(header: list[str], rows: list[list[object]]) -> list[str]:
    def line(cells: list[object]) -> str:
        cells = [f"{c:.4f}" if isinstance(c, float) else str(c) for c in cells]
        return "| " + " | ".join(cells) + " |"

    return [line(header), line(["---"] * len(header)), *[line(row) for row in rows], ""]


def build_report(reports: Path, output: Path) -> str:
    """Assemble the report; figure links are relative to ``output``."""
    validation = _load(reports / "data_validation.json")
    splits = _load(reports / "split_summary.json")
    val = _load(reports / "val_metrics.json")
    test = _load(reports / "test_metrics.json")
    drift = _load(reports / "drift_summary.json")
    simulation = _load(reports / "drift_simulation.json")

    lines = ["## CareReturn pipeline report", "", "### Data", ""]
    lines += [
        f"Validation passed: **{validation['passed']}** - {validation['n_rows']} rows, "
        f"{validation['n_patients']} patients, positive rate {validation['positive_rate']:.4f}",
        "",
    ]
    lines += _table(
        ["split", "rows", "patients", "positive rate"],
        [
            [name, s["rows"], s["patients"], s["positive_rate"]]
            for name, s in splits["splits"].items()
        ],
    )
    lines += [f"Patient overlap: `{splits['patient_overlap']}`", ""]
    lines += [f"### Model metrics (selected: {val['selected']})", ""]
    lines += _table(
        ["metric", "validation", "test"],
        [[m, val["selected_at_threshold"][m], test["metrics"][m]] for m in METRICS],
    )
    figures = Path(os.path.relpath(reports / "figures", output.resolve().parent)).as_posix()
    lines += ["### Test PR curve", "", f"![PR curve]({figures}/pr_curve.png)", ""]
    lines += ["### Test confusion matrix", "", f"![Confusion]({figures}/confusion_matrix.png)", ""]
    lines += ["### Data drift (simulation)", "", f"> {simulation['note']}", ""]
    lines += _table(
        ["batch", "drift share", "critical", "drifted features"],
        [
            [
                name,
                batch["drift_share"],
                batch["critical"],
                ", ".join(f for f, r in batch["features"].items() if r["drifted"]) or "none",
            ]
            for name, batch in simulation["batches"].items()
        ],
    )
    lines += [f"Summary batch: `{simulation['summary_batch']}`", ""]
    top = sorted(drift["features"].items(), key=lambda item: -item[1]["psi"])[:5]
    lines += _table(["feature", "PSI", "drifted"], [[n, r["psi"], r["drifted"]] for n, r in top])
    return "\n".join(lines)


def main() -> None:
    """Write the report file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, default=Path("cml_report.md"))
    args = parser.parse_args()
    args.output.write_text(build_report(args.reports.resolve(), args.output), encoding="utf-8")


if __name__ == "__main__":
    main()
