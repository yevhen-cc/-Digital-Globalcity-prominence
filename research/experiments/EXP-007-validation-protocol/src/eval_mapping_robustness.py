# -*- coding: utf-8 -*-
"""Step 3 auto metrics for MiniLM topic→dimension mapping (no LLM, no human gold)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[4]
_S6 = ROOT / "6主题到世界模型维度的映射" / "run_topic_dimension_mapping.py"
_spec = importlib.util.spec_from_file_location("run_topic_dimension_mapping", _S6)
s6 = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(s6)

MAIN = (
    ROOT
    / "impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1"
    / "viz_main_noexcl_ny_v2/three_models"
)
WITH_EXCL = (
    ROOT
    / "impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1"
    / "viz_serp/three_models"
)
CITY_TOPICS = (
    ROOT
    / "impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1"
    / "03_city_topic_scores/city_topic_scores.csv"
)
DIM_JSON = {
    "oxford": ROOT / "9三模型代入与对照/dimensions/oxford_oegci.json",
    "kearney": ROOT / "9三模型代入与对照/dimensions/kearney_gci.json",
    "gcim": ROOT / "9三模型代入与对照/dimensions/gcim.json",
}
OUT = Path(__file__).resolve().parents[1] / "output" / "D_mapping_auto"
TAUS = [0.15, 0.20, 0.25, 0.30]
BASE_TAU = 0.20
MODELS = ["oxford", "kearney", "gcim"]


def load_sim(model_dir: Path) -> tuple[np.ndarray, list[int], list[int]]:
    df = pd.read_csv(model_dir / "similarity_matrix.csv")
    topic_ids = df["topic_id"].astype(int).tolist()
    dim_ids = [int(c) for c in df.columns if c != "topic_id"]
    sim = df[ [str(d) for d in dim_ids] ].to_numpy(dtype=float)
    return sim, topic_ids, dim_ids


def mapping_from_sim(sim: np.ndarray, tau: float) -> tuple[np.ndarray, int]:
    filt = s6.apply_threshold(sim, tau)
    m = s6.normalize_rows(filt)
    n_fb = 0
    for i in range(m.shape[0]):
        if m[i].sum() == 0:
            m[i, int(np.argmax(sim[i]))] = 1.0
            n_fb += 1
    return m, n_fb


def argmax_agree(a: np.ndarray, b: np.ndarray) -> float:
    return float((a.argmax(1) == b.argmax(1)).mean())


def cell_spearman(a: np.ndarray, b: np.ndarray) -> float:
    rho, _ = spearmanr(a.ravel(), b.ravel())
    return float(rho)


def overall_S(city: pd.DataFrame, m: np.ndarray, topic_ids: list[int], dims: list[dict]) -> pd.Series:
    weights = np.array([float(d["weight"]) for d in dims], dtype=float)
    scores = []
    id_to_i = {tid: i for i, tid in enumerate(topic_ids)}
    for _, row in city.iterrows():
        s_d = np.zeros(len(dims), dtype=float)
        for tid in topic_ids:
            col = f"TopicScore_{tid}"
            if col not in city.columns:
                continue
            s_d += float(row[col]) * m[id_to_i[tid]]
        scores.append(float(s_d @ weights))
    return pd.Series(scores, index=city["city_name"].astype(str))


def dim_payload(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw["dimensions"] if isinstance(raw, dict) and "dimensions" in raw else raw


def field_text(dim: dict, mode: str) -> str:
    name = dim["name"]
    definition = dim.get("definition", "")
    inclusion = dim.get("inclusion", "")
    kws = ", ".join(dim.get("keywords") or [])
    if mode == "def_only":
        return f"Dimension: {name}\nDefinition: {definition}"
    if mode == "def_inc":
        return f"Dimension: {name}\nDefinition: {definition}\nInclusion criteria: {inclusion}"
    # default production (no exclusion)
    return (
        f"Dimension: {name}\nDefinition: {definition}\n"
        f"Inclusion criteria: {inclusion}\nRepresentative keywords: {kws}"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    city = pd.read_csv(CITY_TOPICS)
    tau_rows = []
    excl_rows = []
    dist_rows = []

    for model in MODELS:
        sim, topic_ids, dim_ids = load_sim(MAIN / model)
        dims = dim_payload(DIM_JSON[model])
        dims = sorted(dims, key=lambda d: int(d["dimension_id"]))
        assert [int(d["dimension_id"]) for d in dims] == dim_ids

        base_m, base_fb = mapping_from_sim(sim, BASE_TAU)
        base_S = overall_S(city, base_m, topic_ids, dims)

        for tau in TAUS:
            m, n_fb = mapping_from_sim(sim, tau)
            filt = s6.apply_threshold(sim, tau)
            n_active = int((filt > 0).sum())
            S = overall_S(city, m, topic_ids, dims)
            rho_S, _ = spearmanr(base_S, S)
            tau_rows.append(
                {
                    "model": model,
                    "tau": tau,
                    "n_topics": len(topic_ids),
                    "n_fallback": n_fb,
                    "fallback_share": round(n_fb / len(topic_ids), 4),
                    "nonzero_pairs": n_active,
                    "avg_active_dims": round(n_active / len(topic_ids), 3),
                    "mean_max_M": round(float(m.max(axis=1).mean()), 4),
                    "argmax_agree_vs_tau020": round(argmax_agree(m, base_m), 4),
                    "M_cell_spearman_vs_tau020": round(cell_spearman(m, base_m), 4),
                    "city_overall_S_spearman_vs_tau020": round(float(rho_S), 4),
                    "is_production": tau == BASE_TAU,
                }
            )

        names = {int(d["dimension_id"]): d["name"] for d in dims}
        pred = base_m.argmax(1)
        for j, did in enumerate(dim_ids):
            dist_rows.append(
                {
                    "model": model,
                    "tau": BASE_TAU,
                    "dimension_id": did,
                    "dimension_name": names[did],
                    "n_topics_argmax": int((pred == j).sum()),
                    "share": round(float((pred == j).mean()), 4),
                    "mean_M_on_dim": round(float(base_m[:, j].mean()), 4),
                }
            )

        sim_x, tids_x, _ = load_sim(WITH_EXCL / model)
        # align topic order
        order = [tids_x.index(t) if t in tids_x else None for t in topic_ids]
        if None in order:
            raise SystemExit(f"topic mismatch {model}")
        sim_x = sim_x[np.array(order)]
        m_x, n_fb_x = mapping_from_sim(sim_x, BASE_TAU)
        S_x = overall_S(city, m_x, topic_ids, dims)
        rho_Sx, _ = spearmanr(base_S, S_x)
        excl_rows.append(
            {
                "model": model,
                "tau": BASE_TAU,
                "argmax_agree": round(argmax_agree(base_m, m_x), 4),
                "M_cell_spearman": round(cell_spearman(base_m, m_x), 4),
                "city_overall_S_spearman": round(float(rho_Sx), 4),
                "n_fallback_no_excl": base_fb,
                "n_fallback_with_excl": n_fb_x,
            }
        )

    tau_df = pd.DataFrame(tau_rows)
    excl_df = pd.DataFrame(excl_rows)
    dist_df = pd.DataFrame(dist_rows)
    tau_df.to_csv(OUT / "robustness_tau.csv", index=False, encoding="utf-8-sig")
    excl_df.to_csv(OUT / "robustness_exclusion.csv", index=False, encoding="utf-8-sig")
    dist_df.to_csv(OUT / "argmax_dimension_distribution.csv", index=False, encoding="utf-8-sig")

    summary = {
        "production": {
            "three_models": str(MAIN),
            "include_exclusion": False,
            "tau": BASE_TAU,
            "embedding": "sentence-transformers/all-MiniLM-L6-v2",
            "no_llm_matching": True,
        },
        "headline": {
            "tau_020_vs_015_argmax_agree": {
                r["model"]: float(tau_df[(tau_df.model == r["model"]) & (tau_df.tau == 0.15)]["argmax_agree_vs_tau020"].iloc[0])
                for r in tau_rows
                if r["tau"] == BASE_TAU
            },
            "tau_020_vs_025_argmax_agree": {
                r["model"]: float(tau_df[(tau_df.model == r["model"]) & (tau_df.tau == 0.25)]["argmax_agree_vs_tau020"].iloc[0])
                for r in tau_rows
                if r["tau"] == BASE_TAU
            },
            "exclusion_argmax_agree": {r["model"]: r["argmax_agree"] for r in excl_rows},
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT}")
    print(tau_df.to_string(index=False))
    print(excl_df.to_string(index=False))
    print(dist_df.to_string(index=False))


if __name__ == "__main__":
    main()
