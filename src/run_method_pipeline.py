"""Run the public multilingual method with local input files and a named run."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from paths import CONFIGS_DIR, PIPE_DIR, SRC_DIR, THREE_MODELS_DIR


STAGES = ("translate", "extract", "filter", "cluster", "name", "score", "visibility", "models")


def command_plan(args: argparse.Namespace) -> dict[str, list[str | Path | None]]:
    root = PIPE_DIR / "output"
    extract = root / "runs" / args.run_id
    cluster = root / "bertopic" / "runs" / args.run_id
    down = root / "pipeline" / "runs" / args.run_id
    translated = down / "translation"
    pages = args.pages_dir or translated / "pages"
    names = cluster / "topics_named_modobj.csv"
    vis_dir = down / "visibility"
    shell_args = ["--pages-dir", pages, "--drop-shell-pages"]
    return {
        "translate": [
            SRC_DIR / "translate_pages_to_en.py", "--src-dir", args.raw_pages,
            "--out-dir", translated, "--config", args.llm_config,
        ],
        "extract": [
            SRC_DIR / "extract_units.py", "--pages-dir", pages, "--cities", args.cities,
            "--rules", args.rules, "--run-id", args.run_id, "--no-update-latest",
        ],
        "filter": [
            SRC_DIR / "filter_units_modobj.py", "--units", extract / "units.jsonl",
            "--out", extract / "units_filtered_modobj.jsonl",
        ],
        "cluster": [
            SRC_DIR / "select_best_unit_clustering.py", "--run-id", args.run_id,
            "--units", extract / "units_filtered_modobj.jsonl", "--config", args.cluster_config,
            "--mcs-min", str(args.mcs_min), "--mcs-max", str(args.mcs_max), "--mcs-step", str(args.mcs_step),
            "--no-filter", "--embed-field", "sentence", "--mask-cities", *shell_args,
        ],
        "name": [
            SRC_DIR / "name_unit_topics_modobj.py", "--run-dir", cluster, "--config", args.llm_config,
            *(["--offline"] if args.offline_naming else []),
        ],
        "score": [
            SRC_DIR / "score_city_topics_from_units.py", "--run-id", args.run_id,
            "--occurrence", cluster / "occurrence_topics.jsonl", "--topics-named", names,
            "--source-blend", args.source_blend, *shell_args,
        ],
        "visibility": [
            SRC_DIR / "build_anchored_visibility.py", "--data-dir", args.trends_dir,
            "--cities", args.cities, "--anchor", args.anchor, "--baseline", args.baseline,
            "--out-dir", vis_dir,
        ],
        "models": [
            THREE_MODELS_DIR / "run_three_models.py", "--topics-named", names,
            "--city-topic-scores", down / "03_city_topic_scores" / "city_topic_scores.csv",
            "--visibility", vis_dir / "city_visibility.csv", "--official-dir", args.official_dir,
            "--tau", "0.20", "--no-exclusion", "--output-dir", down / "three_models",
        ],
    }


def save_state(path: Path, settings: dict, completed: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"settings": settings, "completed": completed}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    pages = parser.add_mutually_exclusive_group(required=True)
    pages.add_argument("--raw-pages", type=Path, help="Per-city JSONL to translate")
    pages.add_argument("--pages-dir", type=Path, help="Already English or translated per-city JSONL")
    parser.add_argument("--run-id", required=True, help="Unique identifier for this run")
    parser.add_argument("--cities", type=Path, required=True)
    parser.add_argument("--trends-dir", type=Path)
    parser.add_argument("--official-dir", type=Path)
    parser.add_argument("--rules", type=Path, default=CONFIGS_DIR / "rules.yaml")
    parser.add_argument("--cluster-config", type=Path, default=CONFIGS_DIR / "bertopic.yaml")
    parser.add_argument("--mcs-min", type=int, default=15, help="Smallest HDBSCAN cluster size to try")
    parser.add_argument("--mcs-max", type=int, default=100)
    parser.add_argument("--mcs-step", type=int, default=5)
    parser.add_argument("--llm-config", type=Path, default=CONFIGS_DIR / "downstream.yaml")
    parser.add_argument("--anchor", default="Beijing")
    parser.add_argument("--baseline", default="first")
    parser.add_argument("--source-blend", choices=["mixed", "equal", "effective_pages"], default="equal")
    parser.add_argument("--offline-naming", action="store_true", help="Use deterministic rule-based topic names")
    parser.add_argument("--from-stage", choices=STAGES)
    parser.add_argument("--to-stage", choices=STAGES, default="models")
    args = parser.parse_args()

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_id):
        parser.error("--run-id must start with a letter or digit and use only letters, digits, _ or -")
    if args.mcs_step < 1 or not 2 <= args.mcs_min <= args.mcs_max:
        parser.error("Invalid HDBSCAN sweep range")
    applicable = STAGES if args.raw_pages else STAGES[1:]
    first = args.from_stage or applicable[0]
    if first not in applicable or args.to_stage not in applicable:
        parser.error("The translate stage requires --raw-pages")
    start, stop = applicable.index(first), applicable.index(args.to_stage)
    if start > stop:
        parser.error("--from-stage cannot be later than --to-stage")
    if stop >= applicable.index("visibility") and not args.trends_dir:
        parser.error("--trends-dir is required when running through visibility")
    if args.to_stage == "models" and not args.official_dir:
        parser.error("--official-dir is required when running through models")
    if not args.cities.is_file():
        parser.error(f"City roster not found: {args.cities}")

    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    settings = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items() if key not in {"from_stage", "to_stage"} and value is not None
    }
    state_path = PIPE_DIR / "output" / "pipeline" / "runs" / args.run_id / "method_run.json"
    completed = []
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if any(settings.get(key) != value for key, value in state["settings"].items()):
            parser.error("Existing run settings differ; choose a fresh --run-id")
        completed = state["completed"]
    elif any(path.exists() for path in (
        PIPE_DIR / "output" / "runs" / args.run_id,
        PIPE_DIR / "output" / "bertopic" / "runs" / args.run_id,
        state_path.parent,
    )):
        parser.error("This run ID already has outputs from another entry point; choose a fresh --run-id")
    if list(applicable[:start]) != completed[:start]:
        parser.error(f"Cannot resume at {first}: earlier stages are not complete for this run")
    completed = completed[:start]
    save_state(state_path, settings, completed)

    commands = command_plan(args)
    env = {**os.environ, "CITIES_CSV": str(args.cities), "PYTHONIOENCODING": "utf-8"}
    for stage in applicable[start:stop + 1]:
        params = commands[stage]
        if None in params:
            parser.error(f"Missing input for {stage}")
        command = [sys.executable, *map(str, params)]
        print(f"[{stage}] {shlex.join(command)}", flush=True)
        try:
            subprocess.run(command, env=env, check=True)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"{stage} failed (exit {exc.returncode}); see the preceding output.") from None
        if stage == "translate":
            report_path = state_path.parent / "translation" / "translate_report.json"
            stats = json.loads(report_path.read_text(encoding="utf-8"))["stats"]
            if not stats.get("pages") or any(stats.get(key) for key in ("pending_limit", "translation_failed")):
                raise SystemExit(f"Translation is incomplete; see {report_path}")
        completed.append(stage)
        save_state(state_path, settings, completed)
    print(f"Completed through {args.to_stage}. Local run state: {state_path}")


if __name__ == "__main__":
    main()
