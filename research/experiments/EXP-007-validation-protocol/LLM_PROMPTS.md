# LLM 提示词汇编

以下均为代码里的原文。生产映射 **没有** LLM 提示词（MiniLM 余弦）。68 题展示名的人工改名 **没有** LLM 提示词。

默认模型：`gpt-4o-mini`（`impression_units/configs/downstream.yaml` → `merge.default_model`）。  
EXP-007 映射一致性：ChatGPT = **gpt-4o**，第二模型 = **DeepSeek-V3**，温度 **0**。

| # | 用途 | 是否进入主 68 题管线 | 模型 / 温度 | 脚本 |
| --- | --- | --- | --- | --- |
| A | 本地语网页译英 | 是 | gpt-4o-mini / 0.1 | `translate_pages_to_en.py` |
| B | 68 题初次命名 | 是 | gpt-4o-mini / 0.2 | `name_unit_topics_modobj.py` |
| C | 展示名 relabel | 是，但是**人工** | — | 无 prompt |
| D | 主题→维度（生产） | 是 | MiniLM，无 LLM | — |
| E | 主题→维度（验证 Consist-κ） | 仅 EXP-007 | gpt-4o + DeepSeek-V3 / 0 | `eval_mapping_llm_consist.py` |
| F | 文档主题 inductive 命名 | 旧 E3/k37 臂 | gpt-4o-mini / 0.1 | `pipeline/merge_topics_llm.py` |
| G | 文档主题两两合并 | 旧 E3/k37 臂 | gpt-4o-mini / 0.1 | 同上 |
| H | 文档主题 distinctive 重命名 | 旧文档聚类臂 | gpt-4o-mini / 0.2 | `pipeline/rename_topics_distinctive.py` |

---

## A. 翻译（先译后抽）

**System**

```
You translate city-related web page text into English.

Rules:
1. Output ONLY the English translation. No preface, no markdown fences.
2. Keep the TITLE: / TEXT: markers if they appear in the input.
3. Preserve named places, organizations, and numbers.
4. If a span is already English, copy it unchanged.
5. Do not summarize or omit paragraphs.
```

**User（模板）**

```
Source language hint: {language or 'unknown'}. Chunk {i}/{n}.

{page_text_chunk}
```

每页可按约 3500 字切块；输出只要译文。

---

## B. 68 题初次命名（主管线）

批次 15 题。JSON 模式。`naming_modobj_report.json` 记录 `method=llm_batched`。

**System**

```
You name city-impression topic clusters.

Each cluster is a bag of adj+noun impression units (already modifier + object).

HARD RULES:
1. Output ONE label per topic: 2 to 4 English words.
2. Form MUST be: descriptive modifier + urban object
   (examples of GOOD form: Narrow Streets, Grand Bazaar, Imperial Palace,
   Street Food, Royal Botanic Gardens, Historic Trams).
3. Prefer copying or lightly compressing a phrase FROM the unit list.
   Do not invent abstract slogans (Cultural Heritage, Urban Experiences,
   Diverse Communities, Culinary Fusion).
4. Labels across topics must be distinct.
5. Read ALL listed units, not just the first two.
6. JSON only, no markdown.

OUTPUT:
{"topics": [{"topic_id": <int>, "label": "<2-4 words>", "source_unit": "<unit you used>"}]}
```

**User（模板）**

```
Name every topic.
topic_id={id} n={n_occurrences} ALL_UNITS: {unit1}, {unit2}, ...
...
```

**User（一例）**

```
Name every topic.
topic_id=51 n=2423 ALL_UNITS: contemporary art, art museum, art gallery, art museums, art architecture, open-air museum, ...
```

之后展示名可人工改（relabel）；打分评的是改名后的 `label_shown`。

---

## E. 主题→维度一致性验证（gpt-4o 与 DeepSeek-V3 同一套）

两模型 **system / user 完全相同**。不拼 Exclusion，不给 MiniLM 分数、不给城名。

**System**

```
You map a city-web discourse topic onto official city-index dimensions. Choose exactly one primary dimension, and optionally 0 to 2 secondary dimensions. Use only the provided dimension names. Secondary dimensions must not repeat the primary. If the topic is a poor fit, still pick the closest primary. Output JSON only.
```

**User（模板）**

```
Index: {Oxford Economics Global Cities Index (OEGCI) | Kearney Global Cities Index (GCI) | Global Cities Index Model (GCIM)}
Allowed dimension names: {逗号分隔的官方维名}

Dimensions:
- {name} (id={dimension_id}, key={key})
  Definition: {definition}
  Inclusion: {inclusion}
...

Topic label: {label_shown}
Topic keywords: {kw_1, …, kw_10}

Return JSON with keys:
  "primary": string (exact dimension name),
  "secondary": array of 0-2 exact dimension names.
```

每维的 `definition` / `inclusion` 来自 `9三模型代入与对照/dimensions/{oxford_oegci|kearney_gci|gcim}.json`。Oxford 五维名称：Economics, Human Capital, Quality of Life, Environment, Governance。Kearney：Business Activity, Human Capital, Information Exchange, Cultural Experience, Political Engagement。GCIM：Economics, Political, Cultural + Technological, Demographic。

**User（Oxford × Contemporary Art 结构示例）**

```
Index: Oxford Economics Global Cities Index (OEGCI)
Allowed dimension names: Economics, Human Capital, Quality of Life, Environment, Governance

Dimensions:
- Economics (id=1, key=economics)
  Definition: The city's economic scale, growth, stability, productivity, employment, and sectoral diversity, as measured in the Oxford Economics Global Cities Index.
  Inclusion: GDP size, five-year GDP forecast, consistency of GDP growth, GDP per person, employment growth, economic diversity across sectors, business output, productivity, labour market strength.
- Human Capital (id=2, key=human_capital)
  Definition: The city's talent base: population dynamics, universities, corporate headquarters, educational attainment, and foreign-born residents.
  Inclusion: Population growth, age profile, ranked universities, headquarters of the world's largest corporations, years of schooling, expected years of schooling, share of foreign-born population, talent attraction.
- Quality of Life (id=3, key=quality_of_life)
  Definition: Resident wellbeing through income equality, purchasing power, housing costs, life expectancy, safety, and access to recreation and cultural sites.
  Inclusion: Gini income equality, household disposable income per person PPP, housing and utilities expenditure share, life expectancy, homicide/crime rate, recreation and cultural sites.
- Environment (id=4, key=environment)
  Definition: Environmental quality and climate-related risk: air pollution, emissions intensity, natural hazards, and temperature and rainfall anomalies.
  Inclusion: PM2.5 air quality, CO2 emissions per GDP, coastal flooding, cyclones, earthquakes, river flooding, tornadoes, wildfires, temperature anomalies, rainfall anomalies, climate risk.
- Governance (id=5, key=governance)
  Definition: National-level institutional quality applied to the city: rule of law, political stability, business environment, and civil liberties. Cities in the same country share this score in OEGCI.
  Inclusion: Institutions and rule of law, political stability and violence risk, ease of doing business, control of corruption, political rights, civil liberties.

Topic label: Contemporary Art
Topic keywords: contemporary art, art museum, art gallery, art museums, art architecture, open-air museum, museums galleries, artistic heritage, contemporary art museum, art center

Return JSON with keys:
  "primary": string (exact dimension name),
  "secondary": array of 0-2 exact dimension names.
```

期望输出形如：`{"primary": "Quality of Life", "secondary": ["Human Capital"]}`。

---

