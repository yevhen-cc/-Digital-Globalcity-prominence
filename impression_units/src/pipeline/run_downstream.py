"""
Downstream orchestrator (clean pipeline under impression_units).

Stages:
  01 export topics_initial from unit c-TF-IDF topics
  02 LLM merge (+ inductive naming)
  03 page weights + city topic scores          [= legacy 345]
  04 topic → dimension mapping M_{k,d}         [= legacy 6]
  05 city dimension scores + visibility        [= legacy 78]

Usage:
  .\\.venv\\Scripts\\python.exe impression_units\\src\\pipeline\\run_downstream.py --run-id down_v2
  .\\.venv\\Scripts\\python.exe impression_units\\src\\pipeline\\run_downstream.py --run-id down_v2 --from-stage 04
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PIPE = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
SRC = Path(__file__).resolve().parent
OUT = PIPE / "output" / "pipeline" / "runs"


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--target-k", type=int, default=25)
    ap.add_argument(
        "--from-stage",
        type=str,
        default="01",
        choices=["01", "02", "03", "04", "05"],
    )
    ap.add_argument("--reset-merge", action="store_true")
    ap.add_argument("--model", type=str, default=None)
    args = ap.parse_args()

    py = str(PY if PY.exists() else sys.executable)
    run_dir = OUT / args.run_id

    if args.from_stage <= "01":
        run([py, str(SRC / "export_topics_for_llm.py"), "--run-id", args.run_id])

    topics_initial = run_dir / "01_topics_initial" / "topics_initial.csv"
    if args.from_stage <= "02":
        cmd = [
            py,
            str(SRC / "merge_topics_llm.py"),
            "--run-id",
            args.run_id,
            "--topics-csv",
            str(topics_initial),
            "--target-k",
            str(args.target_k),
        ]
        if args.model:
            cmd += ["--model", args.model]
        if args.reset_merge:
            cmd.append("--reset")
        run(cmd)

    if args.from_stage <= "03":
        merged_dir = run_dir / "02_merged"
        run(
            [
                py,
                str(SRC / "score_city_topics.py"),
                "--run-id",
                args.run_id,
                "--topics-merged",
                str(merged_dir / "topics_merged.csv"),
                "--assignments-merged",
                str(merged_dir / "document_topic_assignments_merged.jsonl"),
                "--topics-initial",
                str(topics_initial),
                "--lineage",
                str(merged_dir / "topic_lineage.json"),
            ]
        )

    if args.from_stage <= "04":
        run([py, str(SRC / "map_topics_to_dimensions.py"), "--run-id", args.run_id])

    if args.from_stage <= "05":
        run([py, str(SRC / "score_city_dimensions.py"), "--run-id", args.run_id])

    print(
        f"\nPipeline finished: {run_dir}\n"
        f"  01: {run_dir / '01_topics_initial'}\n"
        f"  02: {run_dir / '02_merged'}\n"
        f"  03: {run_dir / '03_city_topic_scores'}\n"
        f"  04: {run_dir / '04_topic_dimension_mapping'}\n"
        f"  05: {run_dir / '05_city_dimension_scores'}"
    )


if __name__ == "__main__":
    main()
