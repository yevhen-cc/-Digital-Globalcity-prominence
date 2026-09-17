"""
EXP-003 geo ablation clustering (does NOT overwrite best_mcs65_eom / latest).

C2 residual:  e'_i = L2(e_i - mean_{city(i)} e_j)
C1 nocite:    mask city names / landmarks in text, then SBERT

Usage (from OnlineCityWorld root):
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_geo_ablation_bertopic.py --mode residual --run-id residual_mcs65_eom
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_geo_ablation_bertopic.py --mode nocite --run-id nocite_mcs65_eom
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_doc_bertopic import (  # noqa: E402
    DEFAULT_CFG,
    DEFAULT_ZIP,
    OUTPUT_ROOT,
    build_documents,
    evaluate,
    export_assignments,
    export_topic_info,
    load_cfg,
    make_model,
)

CITY_CSV = CITIES_CSV

# Phrases used only for C1 embedding text. Evaluation still uses true city_id.
PLACE_PHRASES = [
    "grand central station",
    "grand central",
    "times square",
    "central park",
    "empire state",
    "statue of liberty",
    "brooklyn bridge",
    "downtown manhattan",
    "wall street",
    "fifth avenue",
    "tower bridge",
    "buckingham palace",
    "trafalgar square",
    "covent garden",
    "eiffel tower",
    "arc de triomphe",
    "notre dame",
    "champs elysees",
    "champs-élysées",
    "sacre coeur",
    "colosseum",
    "trevi fountain",
    "spanish steps",
    "sagrada familia",
    "park guell",
    "park güell",
    "petronas towers",
    "petronas",
    "grand bazaar",
    "hagia sophia",
    "blue mosque",
    "galata tower",
    "burj khalifa",
    "burj al arab",
    "sheikh zayed",
    "marina bay sands",
    "marina bay",
    "merlion",
    "forbidden city",
    "victoria harbour",
    "victoria harbor",
    "harbour bridge",
    "harbor bridge",
    "opera house",
    "table mountain",
    "christ the redeemer",
    "copacabana",
    "charles bridge",
    "old town square",
    "imperial palace",
    "shibuya",
    "ginza",
    "brandenburg gate",
    "checkpoint charlie",
    "atomium",
    "grand palais",
    "royal palace",
    "thermal baths",
    "jewish quarter",
    "temple street",
    "financial district",
]


def city_phrases_for_mask() -> list[str]:
    phrases: list[str] = []
    if CITY_CSV.exists():
        with CITY_CSV.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                city = (row.get("City") or "").strip()
                if not city:
                    continue
                phrases.append(city)
                phrases.append(city.replace(" ", "_"))
                phrases.append(city.replace(" ", ""))
                # ascii-ish fallbacks
                ascii_city = (
                    city.replace("ã", "a")
                    .replace("á", "a")
                    .replace("é", "e")
                    .replace("ó", "o")
                    .replace("ü", "u")
                    .replace("São", "Sao")
                )
                if ascii_city != city:
                    phrases.append(ascii_city)
                    phrases.append(ascii_city.replace(" ", "_"))
    aliases = [
        "new york city",
        "new york",
        "nyc",
        "manhattan",
        "brooklyn",
        "los angeles",
        "abu dhabi",
        "hong kong",
        "kuala lumpur",
        "tel aviv",
        "sao paulo",
        "são paulo",
        "cape town",
        "rio de janeiro",
        "parisian",
        "londoner",
        "singaporean",
        "emirati",
        "uae",
        "klcc",
    ]
    phrases.extend(aliases)
    # longest first so "New York City" beats "York"
    uniq: list[str] = []
    seen: set[str] = set()
    for p in sorted(phrases, key=len, reverse=True):
        key = p.lower()
        if len(p) < 3 or key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


def mask_geo_text(text: str, city_phrases: list[str], place_phrases: list[str]) -> str:
    out = text
    for p in sorted(place_phrases, key=len, reverse=True):
        out = re.sub(re.escape(p), "[PLACE]", out, flags=re.IGNORECASE)
    for p in city_phrases:
        if " " in p or "_" in p or len(p) >= 5:
            out = re.sub(re.escape(p), "[CITY]", out, flags=re.IGNORECASE)
        else:
            out = re.sub(rf"\b{re.escape(p)}\b", "[CITY]", out, flags=re.IGNORECASE)
    return out


def city_residual_embeddings(embeddings: np.ndarray, city_ids: list[str]) -> np.ndarray:
    emb = np.asarray(embeddings, dtype=np.float64)
    by_city: dict[str, list[int]] = defaultdict(list)
    for i, cid in enumerate(city_ids):
        by_city[str(cid)].append(i)
    residual = emb.copy()
    city_mean_norm: dict[str, float] = {}
    for cid, idxs in by_city.items():
        mu = emb[idxs].mean(axis=0)
        city_mean_norm[cid] = float(np.linalg.norm(mu))
        residual[idxs] = emb[idxs] - mu
    norms = np.linalg.norm(residual, axis=1, keepdims=True)
    residual = residual / np.maximum(norms, 1e-12)
    after = []
    for cid, idxs in by_city.items():
        after.append(float(np.linalg.norm(residual[idxs].mean(axis=0))))
    stats = {
        "n_cities": len(by_city),
        "mean_city_centroid_norm_before": float(np.mean(list(city_mean_norm.values()))),
        "mean_city_centroid_norm_after": float(np.mean(after)),
        "residual_l2_mean": float(np.mean(np.linalg.norm(residual, axis=1))),
    }
    return residual.astype(np.float32), stats


def _hf_snapshot(emb_name: str) -> Path | None:
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    slug = "models--" + emb_name.replace("/", "--")
    snaps = cache / slug / "snapshots"
    if not snaps.exists():
        return None
    cands = [p for p in snaps.iterdir() if p.is_dir()]
    if not cands:
        return None
    return sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[0]


class MiniLMEncoder:
    """Mean-pool MiniLM without SentenceTransformer AutoProcessor (HF offline)."""

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_seq_length = 256

    def encode(
        self,
        sentences,
        batch_size: int = 64,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        **kwargs,
    ):
        torch = self.torch
        texts = list(sentences)
        out = []
        rng = range(0, len(texts), batch_size)
        if show_progress_bar:
            try:
                from tqdm import tqdm

                rng = tqdm(rng, desc="SBERT")
            except Exception:
                pass
        for start in rng:
            batch = texts[start : start + batch_size]
            toks = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            toks = {k: v.to(self.device) for k, v in toks.items()}
            with torch.no_grad():
                hidden = self.model(**toks).last_hidden_state
                mask = toks["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                if normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.append(pooled.cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


def load_sbert(emb_name: str):
    """Load MiniLM from local cache; skip HuggingFace HEAD probes that time out."""
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    local = _hf_snapshot(emb_name)
    if local is None:
        raise SystemExit(
            f"No local HuggingFace snapshot for {emb_name}. "
            "Cannot encode offline."
        )
    print(f"   encoder path={local} (transformers mean-pool, offline)")
    return MiniLMEncoder(str(local))


def main() -> None:
    parser = argparse.ArgumentParser(description="C1/C2 geo-ablation document clustering")
    parser.add_argument("--mode", choices=["residual", "nocite"], required=True)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--min-cluster-size", type=int, default=65)
    parser.add_argument("--cluster-selection-method", type=str, default="eom")
    parser.add_argument("--no-save-model", action="store_true")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    run_id = args.run_id or f"{args.mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = OUTPUT_ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Build documents from zip (same prep as baseline)...")
    docs, prep = build_documents(cfg, args.zip, None)
    city_ids = [d.city_id for d in docs]
    print(f"   prep={prep}")
    (out_dir / "preparation_stats.json").write_text(
        json.dumps(prep, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    emb_name = cfg["embedding_model"]
    batch = int(cfg.get("embedding_batch_size", 64))
    print(f"   loading encoder {emb_name} (offline)...")
    emb_model = load_sbert(emb_name)

    if args.mode == "nocite":
        city_ph = city_phrases_for_mask()
        print(f"2. Mask city/place names ({len(city_ph)} city phrases, {len(PLACE_PHRASES)} places)...")
        texts = [mask_geo_text(d.text, city_ph, PLACE_PHRASES) for d in docs]
        n_city_tok = sum(t.count("[CITY]") for t in texts)
        n_place_tok = sum(t.count("[PLACE]") for t in texts)
        mask_stats = {
            "n_city_replacements": n_city_tok,
            "n_place_replacements": n_place_tok,
            "n_city_phrases": len(city_ph),
            "n_place_phrases": len(PLACE_PHRASES),
        }
        print(f"   mask_stats={mask_stats}")
        (out_dir / "mask_stats.json").write_text(
            json.dumps(mask_stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"3. SBERT encode masked text ({emb_name})...")
        embeddings = np.asarray(
            emb_model.encode(
                texts,
                batch_size=batch,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
        )
        np.save(out_dir / "embeddings.npy", embeddings)
        cluster_embeddings = embeddings
        residual_stats = None
    else:
        texts = [d.text for d in docs]
        if args.embeddings is not None:
            print(f"2. Load embeddings: {args.embeddings}")
            embeddings = np.load(args.embeddings)
            if embeddings.shape[0] != len(docs):
                raise SystemExit(
                    f"embeddings rows={embeddings.shape[0]} != n_docs={len(docs)}"
                )
        else:
            print(f"2. SBERT encode original text ({emb_name})...")
            embeddings = np.asarray(
                emb_model.encode(
                    texts,
                    batch_size=batch,
                    show_progress_bar=True,
                    normalize_embeddings=True,
                )
            )
        np.save(out_dir / "embeddings.npy", embeddings)
        print("3. City-mean residual + L2...")
        cluster_embeddings, residual_stats = city_residual_embeddings(embeddings, city_ids)
        np.save(out_dir / "residual_embeddings.npy", cluster_embeddings)
        print(f"   residual_stats={residual_stats}")
        (out_dir / "residual_stats.json").write_text(
            json.dumps(residual_stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    hp = {
        "min_cluster_size": int(args.min_cluster_size),
        "cluster_selection_method": args.cluster_selection_method,
        "metric": "euclidean",
        "prediction_data": True,
    }
    print(f"4. UMAP+HDBSCAN mcs={hp['min_cluster_size']} {hp['cluster_selection_method']}...")
    topic_model = make_model(emb_model, cfg, hp)
    topics_arr, _ = topic_model.fit_transform(texts, cluster_embeddings)
    topics = list(topics_arr)
    metrics = evaluate(topics, cluster_embeddings, topic_model, target_n=30)
    metrics.update(
        {
            "run_name": f"{args.mode}_mcs{hp['min_cluster_size']}_{hp['cluster_selection_method']}",
            "min_cluster_size": hp["min_cluster_size"],
            "cluster_selection_method": hp["cluster_selection_method"],
            "mode": args.mode,
        }
    )
    print(
        f"   topics={metrics['n_topics']} outliers={metrics['n_outliers']} "
        f"outlier_ratio={metrics['outlier_ratio']}"
    )

    print("5. Export assignments (true city_id kept)...")
    export_assignments(docs, topics, out_dir / "document_topic_assignments.jsonl")
    export_topic_info(topic_model, out_dir / "topic_info_placeholder.json")

    if cfg.get("save_model", True) and not args.no_save_model:
        print("6. Save model...")
        topic_model.save(
            str(out_dir / "bertopic_model"),
            serialization="safetensors",
            save_ctfidf=True,
            save_embedding_model=emb_name,
        )

    report = {
        "run_id": run_id,
        "mode": args.mode,
        "pipeline_stage": "exp003_geo_ablation",
        "zip": str(args.zip),
        "embedding_model": emb_name,
        "preparation_stats": prep,
        "residual_stats": residual_stats,
        "best": metrics,
        "hdbscan": hp,
        "umap": cfg.get("umap"),
        "note": "Does not mirror doc_bertopic/latest. Evaluation uses true city_id.",
        "outputs": {
            "document_topic_assignments": str(out_dir / "document_topic_assignments.jsonl"),
            "report": str(out_dir / "report.json"),
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config_resolved.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"run_id": run_id, "best": metrics}, ensure_ascii=False, indent=2))
    print(f"\nDone. {out_dir}  (latest NOT mirrored)")


if __name__ == "__main__":
    main()
