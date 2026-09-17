"""
Full pipeline: document BERTopic (1–3) then unit c-TF-IDF (4).

Usage:
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_pipeline_doc_then_unit.py --run-id full_v1
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
SRC = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--max-pages-per-city", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-tf", type=int, default=2)
    ap.add_argument("--no-save-model", action="store_true")
    args = ap.parse_args()

    py = str(PY if PY.exists() else sys.executable)
    doc_cmd = [
        py,
        str(SRC / "run_doc_bertopic.py"),
        "--run-id",
        args.run_id,
    ]
    if args.max_pages_per_city is not None:
        doc_cmd += ["--max-pages-per-city", str(args.max_pages_per_city)]
    if args.no_save_model:
        doc_cmd.append("--no-save-model")

    print(">>>", " ".join(doc_cmd), flush=True)
    subprocess.check_call(doc_cmd, cwd=str(ROOT))

    doc_topics = (
        ROOT
        / "impression_units"
        / "output"
        / "doc_bertopic"
        / "runs"
        / args.run_id
        / "document_topic_assignments.jsonl"
    )
    unit_run = f"{args.run_id}_unit_ctfidf"
    unit_cmd = [
        py,
        str(SRC / "represent_unit_ctfidf.py"),
        "--doc-topics",
        str(doc_topics),
        "--run-id",
        unit_run,
        "--top-k",
        str(args.top_k),
        "--min-tf",
        str(args.min_tf),
    ]
    print(">>>", " ".join(unit_cmd), flush=True)
    subprocess.check_call(unit_cmd, cwd=str(ROOT))
    print(f"\nPipeline done.\n  docs: impression_units/output/doc_bertopic/runs/{args.run_id}\n  units: impression_units/output/topic_repr_unit_ctfidf/runs/{unit_run}")


if __name__ == "__main__":
    main()
