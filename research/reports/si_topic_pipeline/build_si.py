# -*- coding: utf-8 -*-
"""Build Nature-style Supplementary Information markdown from archived run tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
APP = ROOT / "research" / "reports" / "k37-process-appendix"
OUT = Path(__file__).resolve().parent / "Supplementary_Information.md"


def pct(x: float) -> str:
    return f"{100 * float(x):.1f}%"


def md_escape(s) -> str:
    t = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    return t.replace("|", "/").replace("\n", " ").strip()


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(md_escape(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def caption(n: int, title: str, body: str) -> str:
    return f"**Supplementary Table {n} | {title}.** {body}"


def source(*items: str) -> str:
    return "*Source:* " + "; ".join(items) + "."


def main() -> None:
    sweep = pd.read_csv(APP / "A1_hdbscan_param_sweep.csv")
    city = pd.read_csv(APP / "A2b_city_concentration.csv")
    named = pd.read_csv(APP / "A3_llm_named_48.csv")
    merge = pd.read_csv(APP / "A4_llm_merge_history.csv")
    lin = pd.read_csv(APP / "A5_37_lineage.csv")
    shared = pd.read_csv(APP / "A7_keywords_shared_across_topics.csv")

    named = named.merge(
        city.rename(columns={"bertopic_id": "topic_id"}),
        on="topic_id",
        how="left",
    )

    st1 = pd.DataFrame(
        [
            ["Google result pages (50 cities × 100 ranks)", "5,000", "Corpus archive `1last_data.zip`; E0 audit"],
            ["Documents after length filter and chunking", "5,952", "Run `best_mcs65_eom`, `preparation_stats.json`"],
            ["Pages kept as a single document (≤5,000 words)", "4,894", "Same as above"],
            ["Pages split into 500–800-word chunks", "106", "Same as above"],
            ["HDBSCAN parameter configurations scanned", "40", "Supplementary Data 1, sheet `02_param_sweep`"],
            ["Document clusters (excluding outliers)", "48", "Selected run `mcs65_eom`"],
            ["Outlier documents (topic −1)", "172 (2.9%)", "Same assignment file"],
            ["c-TF-IDF keywords retained per cluster", "20", "Run `best_mcs65_eom_unit_ctfidf`; `top_k=20`"],
            ["Keyword slots (48 × 20)", "960", "Counted from cluster keyword lists"],
            ["Unique strings among the 20-word lists", "639", "Set union across clusters"],
            ["Keywords shown to the LLM per cluster", "10", "`downstream.yaml`, `merge.max_keywords`"],
            ["Unique strings among the 10-word lists", "340", "Set union across clusters"],
            ["LLM-assigned labels (before merge)", "48", "`topics_named.csv`, run `down_v2`"],
            ["Selected topics after same-domain merge", "37", "`topics_merged.csv`; binding stop rule in Supplementary Table 7"],
            ["Protocol merge ceiling (did not bind)", "25", "`downstream.yaml`, `merge.target_k`"],
            ["Pairwise merge iterations accepted", "11", "`merge_history.jsonl`"],
        ],
        columns=["Quantity", "Value", "Source of the value"],
    )

    st2 = pd.DataFrame(
        [
            ["Embedding model", "sentence-transformers/all-MiniLM-L6-v2"],
            ["UMAP neighbours / components / min_dist / metric / seed", "15 / 5 / 0.0 / cosine / 42"],
            ["HDBSCAN min_cluster_size / method / metric", "65 / excess of mass (eom) / Euclidean"],
            ["Minimum page length", "300 characters (none discarded)"],
            ["Whole-document word limit", "5,000 words"],
            ["Chunk target (min–max)", "650 words (500–800)"],
        ],
        columns=["Setting", "Value"],
    )

    top = sweep.head(8).copy()
    st3 = pd.DataFrame(
        {
            "Rank": range(1, len(top) + 1),
            "Configuration": top["run_name"],
            "min_cluster_size": top["min_cluster_size"].astype(int),
            "Selection method": top["cluster_selection_method"],
            "Clusters": top["n_topics"].astype(int),
            "Outliers": top["n_outliers"].astype(int),
            "Outlier rate": [pct(x) for x in top["outlier_ratio"]],
            "Silhouette (SBERT, cosine)": top["silhouette_sbert_cosine"].map(lambda x: f"{x:.3f}"),
            "DBCV (UMAP)": top["dbcv_umap"].map(lambda x: f"{x:.3f}"),
            "Selection score": top["selection_score"].map(lambda x: f"{x:.4f}"),
            "Selected": ["Yes" if r == "mcs65_eom" else "" for r in top["run_name"]],
        }
    )

    st4 = pd.DataFrame(
        [
            ["Input to keyword step", "Adjective–noun impression units joined to document clusters"],
            ["Units mapped to a cluster", "99,677"],
            ["Units in outlier documents", "654"],
            ["Weighting", "Unit-level class-based TF–IDF (c-TF-IDF)"],
            ["Minimum term frequency within cluster", "2"],
            ["Keywords stored per cluster", "20"],
            ["Keywords passed to the LLM", "First 10 of the c-TF-IDF list"],
        ],
        columns=["Item", "Value"],
    )

    st5 = pd.DataFrame(
        {
            "Cluster ID": city["bertopic_id"].astype(int),
            "Documents": city["n_docs"].astype(int),
            "Cities present": city["n_cities"].astype(int),
            "Dominant city": city["top_city"],
            "Documents in dominant city": city["top_city_docs"].astype(int),
            "Dominant-city share": [pct(x) for x in city["top_city_share"]],
            "City HHI": city["city_hhi"].map(lambda x: f"{x:.3f}"),
            "City-dominated": ["Yes" if x else "No" for x in city["likely_geographic"]],
        }
    )

    st6 = pd.DataFrame(
        {
            "Cluster ID": named["topic_id"].astype(int),
            "Dominant city": named["top_city"],
            "Share": [pct(x) for x in named["top_city_share"]],
            "LLM label": named["label"],
            "LLM domain": named["domain"],
            "Top 5 c-TF-IDF keywords": named.apply(
                lambda r: ", ".join([r[f"kw_{i}"] for i in range(1, 6) if pd.notna(r[f"kw_{i}"]) and str(r[f"kw_{i}"]).strip()]),
                axis=1,
            ),
        }
    )

    st7 = pd.DataFrame(
        {
            "Step": range(1, len(merge) + 1),
            "Topics before": merge["n_before"].astype(int),
            "Topics after": merge["n_after"].astype(int),
            "Source cluster IDs (A)": merge["sources_a_str"],
            "Source cluster IDs (B)": merge["sources_b_str"],
            "Domain constraint": merge["domain"],
            "New label": merge["label"],
            "Model reason (verbatim)": merge["reason"],
        }
    )

    st8 = pd.DataFrame(
        {
            "Final ID": lin["merged_id"].astype(int),
            "Final label": lin["label"],
            "Domain": lin["domain"],
            "Source clusters": lin["n_source_bertopic"].astype(int),
            "BERTopic IDs absorbed": lin["source_bertopic_ids"],
            "Dominant city of each source cluster": lin["source_top_cities"],
            "Top keywords after merge": lin["top_keywords"],
        }
    )

    st9 = shared.rename(columns={"keyword": "Keyword (in a cluster top-10 list)", "n_topics_in_top10": "No. of clusters"})

    text = f"""# Supplementary Information

**Topic construction from web documents: clustering, keywords, and large-language-model merge**

This file contains Supplementary Methods, Supplementary Note 1, Supplementary Tables 1–9 and Supplementary References. Machine-readable copies of every table, including the full 40-row HDBSCAN scan, are provided as **Supplementary Data 1** (Excel workbook). All counts below refer to the archived runs `best_mcs65_eom` (document clustering) and `down_v2` (keyword export, naming and merge) unless a table footnote states otherwise.

## Supplementary Methods

### Corpus

Web pages were collected as the top 100 Google results for each of 50 cities (5,000 pages). Pages shorter than 300 characters were to be removed; none met that criterion. Pages with at most 5,000 words were treated as one document (4,894 pages). Longer pages were split into chunks of 500–800 words targeting 650 words (106 pages), yielding 5,952 documents. Subsequent topic modelling was fitted once on the pooled corpus; city-specific models were not estimated.

### Document clustering

Documents were embedded with `sentence-transformers/all-MiniLM-L6-v2`, reduced with UMAP (15 neighbours, 5 components, minimum distance 0, cosine metric, random seed 42) and clustered with HDBSCAN. Forty combinations of `min_cluster_size` (5–100) and cluster-selection method (excess of mass or leaf) were scored using a composite of outlier rate, cosine silhouette in the original embedding, density-based cluster validity (DBCV) in UMAP space, and penalties for unbalanced cluster sizes. The selected configuration was `min_cluster_size` = 65 with excess of mass, which produced **48 clusters** and 172 outliers (Supplementary Table 3). Cluster count was an outcome of the scan, not a pre-specified *K*.

### Keywords

Adjective–noun impression units were assigned to the document cluster of their parent page. Cluster-specific c-TF-IDF ranked units with term frequency at least 2. The **20** highest-scoring units were stored as the cluster representation; the **first 10** were written to the LLM input table. Keywords therefore describe clusters after they have been formed; they are not the objects that were clustered.

### Naming and merge

Each of the 48 clusters was given an English label and a coarse domain (`art`, `heritage`, `transport`, `food`, `commerce`, `urban_form`, `nature_park`) by `gpt-4o-mini` (temperature 0.1) from the 10-word list. A second prompt then proposed one pairwise merge per iteration, accepted only when the two clusters shared a domain. A protocol ceiling of 25 topics was specified as the coarsest representation to attempt. After 11 accepted merges, no remaining pair shared a domain, so merging stopped. **The selected topic set is therefore 37 topics** (Supplementary Table 7). Downstream city–topic scores in the main text use this 37-topic solution (tag `k37_down_v2`). The ceiling of 25 did not bind; forcing further merges would have mixed domains and was forbidden by the pre-specified rule.

## Supplementary Note 1 | Composition of the 48 document clusters

HDBSCAN was applied to document embeddings, not to a lexicon of near-synonyms. To test whether a cluster behaved as a cross-city semantic theme, we computed the share of documents belonging to the single most frequent city in that cluster (Supplementary Table 5). The median dominant-city share was 98.2%; 44 of 48 clusters had a dominant-city share of at least 60%. Distinctive keywords are typically landmarks of that city (for example, Grand Bazaar, Petronas Twin Towers, harbour bridge). Strings that do recur across clusters are generic tourist phrasing (`public transport` in 14 clusters; `street food` and `panoramic views` in 11 each; Supplementary Table 9).

Four clusters were not city-dominated: cluster 47 (22 cities; travel/airline pages), cluster 0 (Abu Dhabi and Dubai), cluster 1 (Melbourne and Sydney) and cluster 4 (Houston and Los Angeles). After the LLM merge, 35 of 37 final topics still correspond to a single original cluster; only final topics 0 and 1 absorb more than one cluster (11 heritage clusters and 2 art clusters, respectively; Supplementary Table 8). These diagnostics should be read with the 37-topic city profiles in the main text: between-city differences partly reflect whether a city’s pages remained a singleton cluster or were absorbed into the merged heritage topic.

## Contents of tables

- Supplementary Table 1. Inventory of counts, with the file that supplies each number.
- Supplementary Table 2. Preprocessing and clustering settings.
- Supplementary Table 3. HDBSCAN scan (eight highest scores; selected row marked).
- Supplementary Table 4. Keyword-extraction settings.
- Supplementary Table 5. City composition of all 48 clusters.
- Supplementary Table 6. LLM names and the five leading keywords for all 48 clusters.
- Supplementary Table 7. The 11 accepted merge steps and selection of 37 topics.
- Supplementary Table 8. Lineage from 48 clusters to 37 topics.
- Supplementary Table 9. Keywords that appear in at least three cluster top-10 lists.

{caption(1, "Pipeline inventory", "Each row is a quantity used in the main text or in later supplementary tables. Values are not rounded except where a percentage is shown.")}

{table(st1)}

{source("Supplementary Data 1, sheets `01_counts`, `02_param_sweep` and `04_llm_named_48`", "document clustering report `impression_units/output/doc_bertopic/runs/best_mcs65_eom/report.json`", "keyword report `impression_units/output/topic_repr_unit_ctfidf/runs/best_mcs65_eom_unit_ctfidf/report.json`", "merge report `impression_units/output/pipeline/runs/down_v2/02_merged/report.json`")}

**Notes:** a, “Keyword slots” count repeated strings separately (48 clusters × 20 words). b, Unique-string counts collapse repetitions such as `public transport`. c, The configuration file listed a merge ceiling of 25 topics. That ceiling did not bind. Under the pre-specified same-domain rule, **37 is the selected number of topics**.

{caption(2, "Document-preprocessing and clustering settings", "Settings are those of the selected run `best_mcs65_eom`.")}

{table(st2)}

{source("Resolved configuration `impression_units/output/doc_bertopic/runs/best_mcs65_eom/config_resolved.json`", "preparation statistics `preparation_stats.json` in the same folder")}

{caption(3, "HDBSCAN parameter scan", "Configurations are ordered by the archived selection score (highest first). Only the eight highest-scoring rows are printed; all 40 rows are in Supplementary Data 1. Cluster number is an output of HDBSCAN, not an input.")}

{table(st3)}

{source("Supplementary Data 1, sheet `02_param_sweep`", "original file `impression_units/output/doc_bertopic/runs/best_select_v1/model_selection_table.csv`")}

**Notes:** a, Silhouette is cosine similarity on SBERT embeddings of a subsample of non-outlier documents. b, DBCV is computed in the UMAP space used by HDBSCAN. c, The selected row is `mcs65_eom` (48 clusters). Nearby settings (`mcs55_*`, `mcs65_leaf`) give 48 or 49 clusters and similar quality, indicating that 48 is stable in this neighbourhood of the scan.

{caption(4, "Keyword extraction after clustering", "Keywords are a representation of each document cluster, not the clustering input.")}

{table(st4)}

{source("Supplementary Data 1, sheet `01_counts`", "`impression_units/output/topic_repr_unit_ctfidf/runs/best_mcs65_eom_unit_ctfidf/report.json` (`top_k` = 20, `min_tf` = 2)")}

{caption(5, "City composition of the 48 document clusters", "A cluster is marked city-dominated when the most frequent city accounts for at least 60% of its documents. HHI is the Herfindahl–Hirschman index of city shares within the cluster (1 = a single city).")}

{table(st5)}

{source("Supplementary Data 1, sheet `03_clusters_kw_city`", "computed from `impression_units/output/doc_bertopic/runs/best_mcs65_eom/document_topic_assignments.jsonl` (*n* = 5,952 documents; city field `city_name`)")}

**Notes:** a, Cluster identifiers are BERTopic IDs (0–47), excluding outliers (−1). b, Median dominant-city share = 98.2%; mean = 93.0%; 44 of 48 clusters are city-dominated. c, Cluster 47 is the most mixed (22 cities). Cluster 0 is mainly Abu Dhabi and Dubai; cluster 1 is mainly Melbourne and Sydney; cluster 4 is mainly Houston and Los Angeles.

{caption(6, "LLM labels for the 48 clusters", "Each label and domain was produced from the ten leading c-TF-IDF keywords (not from city names). The dominant city is shown only as a diagnostic and was not an LLM input.")}

{table(st6)}

{source("Supplementary Data 1, sheet `04_llm_named_48`", "`impression_units/output/pipeline/runs/down_v2/02_merged/topics_named.csv`", "model `gpt-4o-mini`, temperature 0.1, as recorded in `02_merged/report.json`")}

**Notes:** a, Domain vocabulary is that imposed by the merge policy (`transport`, `food`, `heritage`, `art`, `nature_park`, `commerce`, `urban_form`). b, Some labels are poorly aligned with the keyword list (for example, cluster 0, keywords including `grand mosque` and `cultural capital`, labelled “Smart Transportation Solutions”, domain `transport`). Such domain errors block later same-domain merges.

{caption(7, "Accepted LLM merge steps and selection of 37 topics", "One pair was merged per iteration, and only within a domain. Merging stopped when no remaining pair shared a domain. The selected representation has 37 topics. A protocol ceiling of 25 was listed in the configuration but was not binding.")}

{table(st7)}

{source("Supplementary Data 1, sheet `05_merge_history`", "`impression_units/output/pipeline/runs/down_v2/02_merged/merge_history.jsonl`", "stop rule in `02_merged/report.json` (`stop_reason` = no valid same-domain merge; last rejected pair `heritage` versus `art`)")}

**Notes:** a, Reasons are the model’s English justifications, quoted without editing. b, Steps 2–11 successively absorb heritage clusters into one growing topic (final topic 0 in Supplementary Table 8). Step 1 merges art clusters 1 and 3 (Melbourne/Sydney and Paris). c, Thirty-seven is the selected *K* under the same-domain stopping rule; 25 was a non-binding protocol ceiling.

{caption(8, "Lineage of the 37 topics used downstream", "Final IDs are those in `topics_merged.csv` and in the `k37_down_v2` figures. “Source clusters” counts how many of the original 48 BERTopic clusters were absorbed.")}

{table(st8)}

{source("Supplementary Data 1, sheet `06_lineage_37`", "`impression_units/output/pipeline/runs/down_v2/02_merged/topics_merged.csv`", "`topic_lineage.json` in the same folder")}

**Notes:** a, Final topics 0 and 1 are the only merged topics (11 and 2 source clusters). The remaining 35 topics are renamed single clusters. b, Dominant cities of sources of final topic 0: Lima, Milan, Prague, Rome, Vienna, Oslo, Dublin, Hong Kong, Budapest, Chicago, Tokyo.

{caption(9, "Keywords shared across cluster top-10 lists", "A keyword is listed when it occurs in the ten-word representation of at least three of the 48 clusters. High recurrence indicates generic phrasing rather than a cluster-specific theme.")}

{table(st9)}

{source("Supplementary Data 1, sheet `08_shared_keywords`", "computed from the ten leading c-TF-IDF terms in `topics.csv` of run `best_mcs65_eom_unit_ctfidf`")}

## Supplementary Data

**Supplementary Data 1.** Excel workbook `k37_process_appendix.xlsx` containing the machine-readable tables used to build Supplementary Tables 1–9, including the full 40-row HDBSCAN scan and the 20-word keyword lists. Archived alongside this file at `research/reports/k37-process-appendix/` and, for the pipeline run, at `impression_units/output/pipeline/runs/down_v2/appendix_k37_process/`.

## Supplementary References

1. Grootendorst, M. BERTopic: neural topic modeling with a class-based TF-IDF procedure. Preprint at https://arxiv.org/abs/2203.05794 (2022).
2. McInnes, L., Healy, J. & Melville, J. UMAP: uniform manifold approximation and projection for dimension reduction. Preprint at https://arxiv.org/abs/1802.03426 (2018).
3. McInnes, L., Healy, J. & Astels, S. hdbscan: hierarchical density based clustering. *J. Open Source Softw.* **2**, 205 (2017).
4. Reimers, N. & Gurevych, I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In *Proc. 2019 Conference on Empirical Methods in Natural Language Processing* 3982–3992 (ACL, 2019).
"""
    OUT.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
