/**
 * Nature-style Supplementary Information (.docx)
 * Reads archived CSV tables from research/reports/k37-process-appendix/
 */
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, PageOrientation, HeadingLevel,
  BorderStyle, WidthType, ShadingType, VerticalAlign, PageNumber, LevelFormat,
} = require("docx");

const APP = path.resolve(__dirname, "..", "k37-process-appendix");
const OUT = path.join(__dirname, "Supplementary_Information.docx");
const OUT_ALT = path.join(__dirname, "Supplementary_Information_k37.docx");

function parseCsv(file) {
  const raw = fs.readFileSync(path.join(APP, file), "utf8").replace(/^\uFEFF/, "");
  const rows = [];
  let row = [];
  let cell = "";
  let q = false;
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i];
    if (q) {
      if (c === '"') {
        if (raw[i + 1] === '"') {
          cell += '"';
          i++;
        } else q = false;
      } else cell += c;
    } else if (c === '"') q = true;
    else if (c === ",") {
      row.push(cell);
      cell = "";
    } else if (c === "\n") {
      if (cell.endsWith("\r")) cell = cell.slice(0, -1);
      row.push(cell);
      if (row.some((x) => x !== "")) rows.push(row);
      row = [];
      cell = "";
    } else cell += c;
  }
  if (cell.length || row.length) {
    row.push(cell);
    rows.push(row);
  }
  const headers = rows[0];
  return rows.slice(1).map((r) => {
    const o = {};
    headers.forEach((h, j) => {
      o[h] = r[j] === undefined ? "" : r[j];
    });
    return o;
  });
}

function pct(x) {
  const n = Number(x);
  return Number.isFinite(n) ? `${(100 * n).toFixed(1)}%` : String(x);
}

const thin = { style: BorderStyle.SINGLE, size: 4, color: "666666" };
const thick = { style: BorderStyle.SINGLE, size: 12, color: "000000" };
const borders = { top: thin, bottom: thin, left: thin, right: thin };
const headerBorders = { top: thick, bottom: thick, left: thin, right: thin };

function cell(text, width, opts = {}) {
  const header = !!opts.header;
  const align = opts.align || (header ? AlignmentType.LEFT : AlignmentType.LEFT);
  return new TableCell({
    borders: header ? headerBorders : borders,
    width: { size: width, type: WidthType.DXA },
    shading: header ? { fill: "F3F3F3", type: ShadingType.CLEAR } : undefined,
    verticalAlign: VerticalAlign.CENTER,
    children: [
      new Paragraph({
        alignment: align,
        spacing: { after: 0, before: 0, line: 240 },
        children: [
          new TextRun({
            text: text === null || text === undefined ? "" : String(text),
            bold: header || !!opts.bold,
            italics: !!opts.italics,
            size: opts.size || (header ? 16 : 15),
            font: "Arial",
          }),
        ],
      }),
    ],
  });
}

function makeTable(headers, rows, widths) {
  const head = new TableRow({
    tableHeader: true,
    children: headers.map((h, i) => cell(h, widths[i], { header: true })),
  });
  const body = rows.map(
    (r) => new TableRow({ children: r.map((v, i) => cell(v, widths[i], { size: 15 })) })
  );
  return new Table({
    columnWidths: widths,
    margins: { top: 40, bottom: 40, left: 60, right: 60 },
    rows: [head, ...body],
  });
}

function p(children, extra = {}) {
  return new Paragraph({
    spacing: { after: 160, before: 0, line: 276 },
    ...extra,
    children: Array.isArray(children) ? children : [new TextRun({ text: children, font: "Arial", size: 22 })],
  });
}

function run(text, extra = {}) {
  return new TextRun({ text, font: "Arial", size: 22, ...extra });
}

function caption(n, title, rest) {
  return new Paragraph({
    spacing: { before: 280, after: 120, line: 240 },
    keepNext: true,
    children: [
      run(`Supplementary Table ${n} | `, { bold: true, size: 18 }),
      run(`${title}. `, { bold: true, size: 18 }),
      run(rest, { size: 18 }),
    ],
  });
}

function notes(text) {
  return new Paragraph({
    spacing: { before: 80, after: 80, line: 240 },
    children: [run(text, { size: 16, italics: true })],
  });
}

function source(text) {
  return new Paragraph({
    spacing: { before: 40, after: 240, line: 240 },
    children: [
      run("Source: ", { italics: true, size: 16 }),
      run(text, { italics: true, size: 16 }),
    ],
  });
}

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 360, after: 160 },
    children: [run(text, { bold: true, size: 28 })],
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 240, after: 120 },
    children: [run(text, { bold: true, size: 24 })],
  });
}

const city = parseCsv("A2b_city_concentration.csv");
const named = parseCsv("A3_llm_named_48.csv");
const merge = parseCsv("A4_llm_merge_history.csv");
const lin = parseCsv("A5_37_lineage.csv");
const shared = parseCsv("A7_keywords_shared_across_topics.csv");
const sweep = parseCsv("A1_hdbscan_param_sweep.csv");
const cityById = Object.fromEntries(city.map((r) => [String(r.bertopic_id), r]));

const st1 = [
  ["Google result pages (50 cities × 100 ranks)", "5,000", "Corpus archive; E0 audit"],
  ["Documents after length filter and chunking", "5,952", "Run best_mcs65_eom, preparation_stats.json"],
  ["Pages kept as a single document (≤5,000 words)", "4,894", "Same as previous row"],
  ["Pages split into 500–800-word chunks", "106", "Same as previous row"],
  ["HDBSCAN configurations scanned", "40", "Supplementary Data 1, sheet 02_param_sweep"],
  ["Document clusters (excluding outliers)", "48", "Selected run mcs65_eom"],
  ["Outlier documents (topic −1)", "172 (2.9%)", "Document–topic assignment file"],
  ["c-TF-IDF keywords retained per cluster", "20", "Run best_mcs65_eom_unit_ctfidf; top_k = 20"],
  ["Keyword slots (48 × 20)", "960", "Counted from cluster keyword lists"],
  ["Unique strings among the 20-word lists", "639", "Set union across clusters"],
  ["Keywords shown to the LLM per cluster", "10", "downstream.yaml, merge.max_keywords"],
  ["Unique strings among the 10-word lists", "340", "Set union across clusters"],
  ["LLM-assigned labels (before merge)", "48", "topics_named.csv, run down_v2"],
  ["Selected topics after same-domain merge", "37", "topics_merged.csv; binding stop rule in Supplementary Table 7"],
  ["Protocol merge ceiling (did not bind)", "25", "downstream.yaml, merge.target_k"],
  ["Pairwise merge iterations accepted", "11", "merge_history.jsonl"],
];

const st2 = [
  ["Embedding model", "sentence-transformers/all-MiniLM-L6-v2"],
  ["UMAP neighbours / components / min_dist / metric / seed", "15 / 5 / 0.0 / cosine / 42"],
  ["HDBSCAN min_cluster_size / method / metric", "65 / excess of mass (eom) / Euclidean"],
  ["Minimum page length", "300 characters (none discarded)"],
  ["Whole-document word limit", "5,000 words"],
  ["Chunk target (min–max)", "650 words (500–800)"],
];

const st3 = sweep.slice(0, 8).map((r, i) => [
  String(i + 1),
  r.run_name,
  r.min_cluster_size,
  r.cluster_selection_method,
  r.n_topics,
  r.n_outliers,
  pct(r.outlier_ratio),
  Number(r.silhouette_sbert_cosine).toFixed(3),
  Number(r.dbcv_umap).toFixed(3),
  Number(r.selection_score).toFixed(4),
  r.run_name === "mcs65_eom" ? "Yes" : "",
]);

const st4 = [
  ["Input to keyword step", "Adjective–noun impression units joined to document clusters"],
  ["Units mapped to a cluster", "99,677"],
  ["Units in outlier documents", "654"],
  ["Weighting", "Unit-level class-based TF–IDF (c-TF-IDF)"],
  ["Minimum term frequency within cluster", "2"],
  ["Keywords stored per cluster", "20"],
  ["Keywords passed to the LLM", "First 10 of the c-TF-IDF list"],
];

const st5 = city.map((r) => [
  r.bertopic_id,
  r.n_docs,
  r.n_cities,
  r.top_city,
  r.top_city_docs,
  pct(r.top_city_share),
  Number(r.city_hhi).toFixed(3),
  String(r.likely_geographic).toLowerCase() === "true" ? "Yes" : "No",
]);

const st6 = named.map((r) => {
  const c = cityById[String(r.topic_id)] || {};
  const kws = [r.kw_1, r.kw_2, r.kw_3, r.kw_4, r.kw_5].filter(Boolean).join(", ");
  return [r.topic_id, c.top_city || "", pct(c.top_city_share), r.label, r.domain, kws];
});

const st7 = merge.map((r, i) => [
  String(i + 1),
  r.n_before,
  r.n_after,
  r.sources_a_str,
  r.sources_b_str,
  r.domain,
  r.label,
  r.reason,
]);

const st8 = lin.map((r) => [
  r.merged_id,
  r.label,
  r.domain,
  r.n_source_bertopic,
  r.source_bertopic_ids,
  r.source_top_cities,
  r.top_keywords,
]);

const st9 = shared.map((r) => [r.keyword, r.n_topics_in_top10]);

const footer = new Footer({
  children: [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      children: [
        run("Supplementary Information  ·  Page ", { size: 16, color: "555555" }),
        new TextRun({ children: [PageNumber.CURRENT], font: "Arial", size: 16, color: "555555" }),
      ],
    }),
  ],
});

const header = new Header({
  children: [
    new Paragraph({
      alignment: AlignmentType.RIGHT,
      children: [run("OnlineCityWorld  ·  topic-construction pipeline  ·  run down_v2", { size: 16, color: "666666", italics: true })],
    }),
  ],
});

const pagePortrait = {
  margin: { top: 1134, right: 1134, bottom: 1134, left: 1134 },
  size: { orientation: PageOrientation.PORTRAIT },
};
const pageLand = {
  margin: { top: 864, right: 864, bottom: 864, left: 864 },
  size: { orientation: PageOrientation.LANDSCAPE },
};

const W = 9360;
const WL = 13680;

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      {
        id: "Title",
        name: "Title",
        basedOn: "Normal",
        run: { size: 40, bold: true, color: "000000", font: "Arial" },
        paragraph: { spacing: { before: 0, after: 120 }, alignment: AlignmentType.CENTER },
      },
      {
        id: "Heading1",
        name: "Heading 1",
        basedOn: "Normal",
        next: "Normal",
        quickFormat: true,
        run: { size: 28, bold: true, color: "000000", font: "Arial" },
        paragraph: { spacing: { before: 360, after: 160 }, outlineLevel: 0 },
      },
      {
        id: "Heading2",
        name: "Heading 2",
        basedOn: "Normal",
        next: "Normal",
        quickFormat: true,
        run: { size: 24, bold: true, color: "000000", font: "Arial" },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 },
      },
    ],
  },
  numbering: {
    config: [
      {
        reference: "contents",
        levels: [
          {
            level: 0,
            format: LevelFormat.BULLET,
            text: "•",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: 360, hanging: 180 } } },
          },
        ],
      },
    ],
  },
  sections: [
    {
      properties: { page: pagePortrait },
      headers: { default: header },
      footers: { default: footer },
      children: [
        new Paragraph({ heading: HeadingLevel.TITLE, children: [run("Supplementary Information", { bold: true, size: 40 })] }),
        p([run("Topic construction from web documents: clustering, keywords, and large-language-model merge", { italics: true, size: 22 })], { alignment: AlignmentType.CENTER }),
        p("This file contains Supplementary Methods, Supplementary Note 1, Supplementary Tables 1–9 and Supplementary References. Machine-readable copies of every table, including the full 40-row HDBSCAN scan, are provided as Supplementary Data 1 (Excel workbook). All counts refer to archived runs best_mcs65_eom (document clustering) and down_v2 (keyword export, naming and merge) unless a table note states otherwise."),

        h1("Supplementary Methods"),
        h2("Corpus"),
        p("Web pages were collected as the top 100 Google results for each of 50 cities (5,000 pages). Pages shorter than 300 characters were to be removed; none met that criterion. Pages with at most 5,000 words were treated as one document (4,894 pages). Longer pages were split into chunks of 500–800 words targeting 650 words (106 pages), yielding 5,952 documents. Subsequent topic modelling was fitted once on the pooled corpus; city-specific models were not estimated."),
        h2("Document clustering"),
        p("Documents were embedded with sentence-transformers/all-MiniLM-L6-v2, reduced with UMAP (15 neighbours, 5 components, minimum distance 0, cosine metric, random seed 42) and clustered with HDBSCAN. Forty combinations of min_cluster_size (5–100) and cluster-selection method (excess of mass or leaf) were scored using a composite of outlier rate, cosine silhouette in the original embedding, density-based cluster validity (DBCV) in UMAP space, and penalties for unbalanced cluster sizes. The selected configuration was min_cluster_size = 65 with excess of mass, which produced 48 clusters and 172 outliers (Supplementary Table 3). Cluster count was an outcome of the scan, not a pre-specified K."),
        h2("Keywords"),
        p("Adjective–noun impression units were assigned to the document cluster of their parent page. Cluster-specific c-TF-IDF ranked units with term frequency at least 2. The 20 highest-scoring units were stored as the cluster representation; the first 10 were written to the LLM input table. Keywords therefore describe clusters after they have been formed; they are not the objects that were clustered."),
        h2("Naming and merge"),
        p("Each of the 48 clusters was given an English label and a coarse domain (art, heritage, transport, food, commerce, urban_form, nature_park) by gpt-4o-mini (temperature 0.1) from the 10-word list. A second prompt then proposed one pairwise merge per iteration, accepted only when the two clusters shared a domain. A protocol ceiling of 25 topics was specified as the coarsest representation to attempt. After 11 accepted merges, no remaining pair shared a domain, so merging stopped. The selected topic set is therefore 37 topics (Supplementary Table 7). Downstream city–topic scores in the main text use this 37-topic solution (tag k37_down_v2). The ceiling of 25 did not bind; forcing further merges would have mixed domains and was forbidden by the pre-specified rule."),

        h1("Supplementary Note 1 | Composition of the 48 document clusters"),
        p("HDBSCAN was applied to document embeddings, not to a lexicon of near-synonyms. To test whether a cluster behaved as a cross-city semantic theme, we computed the share of documents belonging to the single most frequent city in that cluster (Supplementary Table 5). The median dominant-city share was 98.2%; 44 of 48 clusters had a dominant-city share of at least 60%. Distinctive keywords are typically landmarks of that city (for example, Grand Bazaar, Petronas Twin Towers, harbour bridge). Strings that do recur across clusters are generic tourist phrasing (public transport in 14 clusters; street food and panoramic views in 11 each; Supplementary Table 9)."),
        p("Four clusters were not city-dominated: cluster 47 (22 cities; travel/airline pages), cluster 0 (Abu Dhabi and Dubai), cluster 1 (Melbourne and Sydney) and cluster 4 (Houston and Los Angeles). After the LLM merge, 35 of 37 final topics still correspond to a single original cluster; only final topics 0 and 1 absorb more than one cluster (11 heritage clusters and 2 art clusters, respectively; Supplementary Table 8). These diagnostics should be read with the 37-topic city profiles in the main text: between-city differences partly reflect whether a city’s pages remained a singleton cluster or were absorbed into the merged heritage topic."),

        caption(1, "Pipeline inventory", "Each row is a quantity used in the main text or in later supplementary tables. Values are not rounded except where a percentage is shown."),
        makeTable(["Quantity", "Value", "Source of the value"], st1, [3600, 1760, 4000]),
        notes("Notes: a, Keyword slots count repeated strings separately (48 × 20). b, Unique-string counts collapse repetitions such as public transport. c, The configuration file listed a merge ceiling of 25 topics. That ceiling did not bind. Under the pre-specified same-domain rule, 37 is the selected number of topics."),
        source("Supplementary Data 1, sheets 01_counts, 02_param_sweep and 04_llm_named_48; document clustering report impression_units/output/doc_bertopic/runs/best_mcs65_eom/report.json; keyword report .../best_mcs65_eom_unit_ctfidf/report.json; merge report .../down_v2/02_merged/report.json."),

        caption(2, "Document-preprocessing and clustering settings", "Settings are those of the selected run best_mcs65_eom."),
        makeTable(["Setting", "Value"], st2, [4000, 5360]),
        source("Resolved configuration impression_units/output/doc_bertopic/runs/best_mcs65_eom/config_resolved.json and preparation_stats.json in the same folder."),

        caption(3, "HDBSCAN parameter scan", "Configurations are ordered by the archived selection score (highest first). Only the eight highest-scoring rows are printed; all 40 rows are in Supplementary Data 1. Cluster number is an output of HDBSCAN, not an input."),
        makeTable(
          ["Rank", "Config.", "MCS", "Method", "Clusters", "Outliers", "Outlier rate", "Silhouette", "DBCV", "Score", "Selected"],
          st3,
          [480, 1080, 620, 720, 780, 780, 1000, 880, 720, 860, 1440]
        ),
        notes("Notes: a, Silhouette is cosine similarity on SBERT embeddings of non-outlier documents. b, DBCV is computed in UMAP space. c, The selected row is mcs65_eom (48 clusters). Nearby settings give 48 or 49 clusters."),
        source("Supplementary Data 1, sheet 02_param_sweep; original file impression_units/output/doc_bertopic/runs/best_select_v1/model_selection_table.csv."),

        caption(4, "Keyword extraction after clustering", "Keywords are a representation of each document cluster, not the clustering input."),
        makeTable(["Item", "Value"], st4, [4000, 5360]),
        source("Supplementary Data 1, sheet 01_counts; impression_units/output/topic_repr_unit_ctfidf/runs/best_mcs65_eom_unit_ctfidf/report.json (top_k = 20, min_tf = 2)."),
      ],
    },
    {
      properties: { page: pageLand },
      headers: { default: header },
      footers: { default: footer },
      children: [
        caption(5, "City composition of the 48 document clusters", "A cluster is marked city-dominated when the most frequent city accounts for at least 60% of its documents. HHI is the Herfindahl–Hirschman index of city shares within the cluster (1 = a single city)."),
        makeTable(
          ["Cluster ID", "Documents", "Cities", "Dominant city", "Docs in dominant city", "Share", "City HHI", "City-dominated"],
          st5,
          [1400, 1400, 1200, 2200, 2200, 1400, 1400, 2480]
        ),
        notes("Notes: a, Cluster identifiers are BERTopic IDs 0–47, excluding outliers (−1). b, Median dominant-city share = 98.2%; mean = 93.0%; 44 of 48 clusters are city-dominated. c, Cluster 47 is the most mixed (22 cities)."),
        source("Supplementary Data 1, sheet 03_clusters_kw_city; computed from document_topic_assignments.jsonl of run best_mcs65_eom (n = 5,952; field city_name)."),

        caption(6, "LLM labels for the 48 clusters", "Each label and domain was produced from the ten leading c-TF-IDF keywords (not from city names). The dominant city is shown only as a diagnostic and was not an LLM input."),
        makeTable(
          ["Cluster ID", "Dominant city", "Share", "LLM label", "Domain", "Top 5 c-TF-IDF keywords"],
          st6,
          [1200, 1800, 1100, 3200, 1400, 4980]
        ),
        notes("Notes: a, Domain vocabulary is that imposed by the merge policy. b, Some labels are poorly aligned with the keyword list (for example, cluster 0 labelled Smart Transportation Solutions). Such domain errors block later same-domain merges."),
        source("Supplementary Data 1, sheet 04_llm_named_48; topics_named.csv of run down_v2; model gpt-4o-mini, temperature 0.1 (02_merged/report.json)."),

        caption(7, "Accepted LLM merge steps and selection of 37 topics", "One pair was merged per iteration, and only within a domain. Merging stopped when no remaining pair shared a domain. The selected representation has 37 topics. A protocol ceiling of 25 was listed in the configuration but was not binding."),
        makeTable(
          ["Step", "Before", "After", "Source IDs (A)", "Source IDs (B)", "Domain", "New label", "Model reason (verbatim)"],
          st7,
          [700, 800, 800, 1600, 1400, 1200, 2600, 4580]
        ),
        notes("Notes: a, Reasons are the model’s English justifications, quoted without editing. b, Steps 2–11 absorb heritage clusters into one growing topic (final topic 0). Step 1 merges art clusters 1 and 3. c, Thirty-seven is the selected K under the same-domain stopping rule; 25 was a non-binding protocol ceiling."),
        source("Supplementary Data 1, sheet 05_merge_history; merge_history.jsonl of run down_v2; stop_reason in 02_merged/report.json (heritage versus art)."),

        caption(8, "Lineage of the 37 topics used downstream", "Final IDs are those in topics_merged.csv and in the k37_down_v2 figures. Source clusters counts how many of the original 48 BERTopic clusters were absorbed."),
        makeTable(
          ["Final ID", "Final label", "Domain", "N sources", "BERTopic IDs absorbed", "Dominant city of each source", "Top keywords after merge"],
          st8,
          [900, 2800, 1300, 1100, 2200, 2680, 2700]
        ),
        notes("Notes: a, Final topics 0 and 1 are the only merged topics (11 and 2 source clusters). The remaining 35 topics are renamed single clusters. b, Sources of final topic 0: Lima, Milan, Prague, Rome, Vienna, Oslo, Dublin, Hong Kong, Budapest, Chicago, Tokyo."),
        source("Supplementary Data 1, sheet 06_lineage_37; topics_merged.csv and topic_lineage.json of run down_v2."),

        caption(9, "Keywords shared across cluster top-10 lists", "A keyword is listed when it occurs in the ten-word representation of at least three of the 48 clusters."),
        makeTable(["Keyword (in a cluster top-10 list)", "No. of clusters"], st9, [9000, 4680]),
        source("Supplementary Data 1, sheet 08_shared_keywords; ten leading c-TF-IDF terms in topics.csv of run best_mcs65_eom_unit_ctfidf."),
      ],
    },
    {
      properties: { page: pagePortrait },
      headers: { default: header },
      footers: { default: footer },
      children: [
        h1("Supplementary Data"),
        p("Supplementary Data 1. Excel workbook k37_process_appendix.xlsx containing the machine-readable tables used to build Supplementary Tables 1–9, including the full 40-row HDBSCAN scan and the 20-word keyword lists. Archived at research/reports/k37-process-appendix/ and, for the pipeline run, at impression_units/output/pipeline/runs/down_v2/appendix_k37_process/."),
        h1("Supplementary References"),
        p("1. Grootendorst, M. BERTopic: neural topic modeling with a class-based TF-IDF procedure. Preprint at https://arxiv.org/abs/2203.05794 (2022)."),
        p("2. McInnes, L., Healy, J. & Melville, J. UMAP: uniform manifold approximation and projection for dimension reduction. Preprint at https://arxiv.org/abs/1802.03426 (2018)."),
        p("3. McInnes, L., Healy, J. & Astels, S. hdbscan: hierarchical density based clustering. J. Open Source Softw. 2, 205 (2017)."),
        p("4. Reimers, N. & Gurevych, I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In Proc. 2019 Conference on Empirical Methods in Natural Language Processing 3982–3992 (ACL, 2019)."),
      ],
    },
  ],
});

Packer.toBuffer(doc).then((buf) => {
  const dest = (() => {
    try {
      fs.writeFileSync(OUT, buf);
      return OUT;
    } catch (e) {
      fs.writeFileSync(OUT_ALT, buf);
      return OUT_ALT;
    }
  })();
  console.log("wrote", dest, buf.length);
});
