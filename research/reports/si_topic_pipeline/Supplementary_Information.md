# Supplementary Information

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

**Supplementary Table 1 | Pipeline inventory.** Each row is a quantity used in the main text or in later supplementary tables. Values are not rounded except where a percentage is shown.

| Quantity | Value | Source of the value |
| --- | --- | --- |
| Google result pages (50 cities × 100 ranks) | 5,000 | Corpus archive `1last_data.zip`; E0 audit |
| Documents after length filter and chunking | 5,952 | Run `best_mcs65_eom`, `preparation_stats.json` |
| Pages kept as a single document (≤5,000 words) | 4,894 | Same as above |
| Pages split into 500–800-word chunks | 106 | Same as above |
| HDBSCAN parameter configurations scanned | 40 | Supplementary Data 1, sheet `02_param_sweep` |
| Document clusters (excluding outliers) | 48 | Selected run `mcs65_eom` |
| Outlier documents (topic −1) | 172 (2.9%) | Same assignment file |
| c-TF-IDF keywords retained per cluster | 20 | Run `best_mcs65_eom_unit_ctfidf`; `top_k=20` |
| Keyword slots (48 × 20) | 960 | Counted from cluster keyword lists |
| Unique strings among the 20-word lists | 639 | Set union across clusters |
| Keywords shown to the LLM per cluster | 10 | `downstream.yaml`, `merge.max_keywords` |
| Unique strings among the 10-word lists | 340 | Set union across clusters |
| LLM-assigned labels (before merge) | 48 | `topics_named.csv`, run `down_v2` |
| Selected topics after same-domain merge | 37 | `topics_merged.csv`; binding stop rule in Supplementary Table 7 |
| Protocol merge ceiling (did not bind) | 25 | `downstream.yaml`, `merge.target_k` |
| Pairwise merge iterations accepted | 11 | `merge_history.jsonl` |

*Source:* Supplementary Data 1, sheets `01_counts`, `02_param_sweep` and `04_llm_named_48`; document clustering report `impression_units/output/doc_bertopic/runs/best_mcs65_eom/report.json`; keyword report `impression_units/output/topic_repr_unit_ctfidf/runs/best_mcs65_eom_unit_ctfidf/report.json`; merge report `impression_units/output/pipeline/runs/down_v2/02_merged/report.json`.

**Notes:** a, “Keyword slots” count repeated strings separately (48 clusters × 20 words). b, Unique-string counts collapse repetitions such as `public transport`. c, The configuration file listed a merge ceiling of 25 topics. That ceiling did not bind. Under the pre-specified same-domain rule, **37 is the selected number of topics**.

**Supplementary Table 2 | Document-preprocessing and clustering settings.** Settings are those of the selected run `best_mcs65_eom`.

| Setting | Value |
| --- | --- |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| UMAP neighbours / components / min_dist / metric / seed | 15 / 5 / 0.0 / cosine / 42 |
| HDBSCAN min_cluster_size / method / metric | 65 / excess of mass (eom) / Euclidean |
| Minimum page length | 300 characters (none discarded) |
| Whole-document word limit | 5,000 words |
| Chunk target (min–max) | 650 words (500–800) |

*Source:* Resolved configuration `impression_units/output/doc_bertopic/runs/best_mcs65_eom/config_resolved.json`; preparation statistics `preparation_stats.json` in the same folder.

**Supplementary Table 3 | HDBSCAN parameter scan.** Configurations are ordered by the archived selection score (highest first). Only the eight highest-scoring rows are printed; all 40 rows are in Supplementary Data 1. Cluster number is an output of HDBSCAN, not an input.

| Rank | Configuration | min_cluster_size | Selection method | Clusters | Outliers | Outlier rate | Silhouette (SBERT, cosine) | DBCV (UMAP) | Selection score | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | mcs65_eom | 65 | eom | 48 | 172 | 2.9% | 0.255 | 0.788 | 2.6266 | Yes |
| 2 | mcs55_leaf | 55 | leaf | 49 | 188 | 3.2% | 0.257 | 0.789 | 2.6246 |  |
| 3 | mcs55_eom | 55 | eom | 49 | 188 | 3.2% | 0.257 | 0.789 | 2.6236 |  |
| 4 | mcs65_leaf | 65 | leaf | 48 | 172 | 2.9% | 0.253 | 0.788 | 2.6219 |  |
| 5 | mcs40_eom | 40 | eom | 49 | 178 | 3.0% | 0.260 | 0.774 | 2.6192 |  |
| 6 | mcs35_eom | 35 | eom | 49 | 178 | 3.0% | 0.258 | 0.775 | 2.6155 |  |
| 7 | mcs60_leaf | 60 | leaf | 48 | 167 | 2.8% | 0.256 | 0.767 | 2.6091 |  |
| 8 | mcs25_eom | 25 | eom | 50 | 125 | 2.1% | 0.250 | 0.780 | 2.6042 |  |

*Source:* Supplementary Data 1, sheet `02_param_sweep`; original file `impression_units/output/doc_bertopic/runs/best_select_v1/model_selection_table.csv`.

**Notes:** a, Silhouette is cosine similarity on SBERT embeddings of a subsample of non-outlier documents. b, DBCV is computed in the UMAP space used by HDBSCAN. c, The selected row is `mcs65_eom` (48 clusters). Nearby settings (`mcs55_*`, `mcs65_leaf`) give 48 or 49 clusters and similar quality, indicating that 48 is stable in this neighbourhood of the scan.

**Supplementary Table 4 | Keyword extraction after clustering.** Keywords are a representation of each document cluster, not the clustering input.

| Item | Value |
| --- | --- |
| Input to keyword step | Adjective–noun impression units joined to document clusters |
| Units mapped to a cluster | 99,677 |
| Units in outlier documents | 654 |
| Weighting | Unit-level class-based TF–IDF (c-TF-IDF) |
| Minimum term frequency within cluster | 2 |
| Keywords stored per cluster | 20 |
| Keywords passed to the LLM | First 10 of the c-TF-IDF list |

*Source:* Supplementary Data 1, sheet `01_counts`; `impression_units/output/topic_repr_unit_ctfidf/runs/best_mcs65_eom_unit_ctfidf/report.json` (`top_k` = 20, `min_tf` = 2).

**Supplementary Table 5 | City composition of the 48 document clusters.** A cluster is marked city-dominated when the most frequent city accounts for at least 60% of its documents. HHI is the Herfindahl–Hirschman index of city shares within the cluster (1 = a single city).

| Cluster ID | Documents | Cities present | Dominant city | Documents in dominant city | Dominant-city share | City HHI | City-dominated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 241 | 14 | Abu Dhabi | 110 | 45.6% | 0.417 | No |
| 1 | 210 | 4 | Melbourne | 110 | 52.4% | 0.492 | No |
| 2 | 179 | 4 | London | 175 | 97.8% | 0.956 | Yes |
| 3 | 177 | 7 | Paris | 167 | 94.3% | 0.891 | Yes |
| 4 | 169 | 7 | Houston | 93 | 55.0% | 0.470 | No |
| 5 | 153 | 2 | Lima | 152 | 99.4% | 0.987 | Yes |
| 6 | 153 | 6 | Milan | 139 | 90.8% | 0.830 | Yes |
| 7 | 135 | 3 | Lisbon | 133 | 98.5% | 0.971 | Yes |
| 8 | 132 | 14 | Miami | 114 | 86.4% | 0.748 | Yes |
| 9 | 128 | 2 | Prague | 127 | 99.2% | 0.985 | Yes |
| 10 | 127 | 3 | Singapore | 125 | 98.4% | 0.969 | Yes |
| 11 | 125 | 4 | Rome | 120 | 96.0% | 0.922 | Yes |
| 12 | 123 | 3 | Vancouver | 120 | 97.6% | 0.952 | Yes |
| 13 | 123 | 2 | Cairo | 113 | 91.9% | 0.851 | Yes |
| 14 | 122 | 2 | Berlin | 121 | 99.2% | 0.984 | Yes |
| 15 | 122 | 2 | Kuala Lumpur | 121 | 99.2% | 0.984 | Yes |
| 16 | 121 | 2 | Vienna | 120 | 99.2% | 0.984 | Yes |
| 17 | 118 | 3 | Barcelona | 115 | 97.5% | 0.950 | Yes |
| 18 | 118 | 1 | Stockholm | 118 | 100.0% | 1.000 | Yes |
| 19 | 118 | 1 | Seoul | 118 | 100.0% | 1.000 | Yes |
| 20 | 117 | 6 | Philadelphia | 109 | 93.2% | 0.869 | Yes |
| 21 | 116 | 2 | Taipei | 115 | 99.1% | 0.983 | Yes |
| 22 | 116 | 3 | Oslo | 114 | 98.3% | 0.966 | Yes |
| 23 | 115 | 3 | Santiago | 113 | 98.3% | 0.966 | Yes |
| 24 | 113 | 2 | Geneva | 112 | 99.1% | 0.983 | Yes |
| 25 | 112 | 2 | São Paulo | 111 | 99.1% | 0.982 | Yes |
| 26 | 111 | 1 | Copenhagen | 111 | 100.0% | 1.000 | Yes |
| 27 | 110 | 1 | Istanbul | 110 | 100.0% | 1.000 | Yes |
| 28 | 109 | 3 | Dublin | 107 | 98.2% | 0.964 | Yes |
| 29 | 108 | 2 | Boston | 107 | 99.1% | 0.982 | Yes |
| 30 | 107 | 1 | Helsinki | 107 | 100.0% | 1.000 | Yes |
| 31 | 106 | 3 | Toronto | 104 | 98.1% | 0.963 | Yes |
| 32 | 105 | 3 | Atlanta | 103 | 98.1% | 0.962 | Yes |
| 33 | 105 | 1 | Hong Kong | 105 | 100.0% | 1.000 | Yes |
| 34 | 104 | 1 | Budapest | 104 | 100.0% | 1.000 | Yes |
| 35 | 103 | 2 | Riyadh | 101 | 98.1% | 0.962 | Yes |
| 36 | 103 | 1 | Brussels | 103 | 100.0% | 1.000 | Yes |
| 37 | 102 | 2 | Tel Aviv | 101 | 99.0% | 0.981 | Yes |
| 38 | 101 | 3 | Chicago | 99 | 98.0% | 0.961 | Yes |
| 39 | 100 | 2 | Madrid | 97 | 97.0% | 0.942 | Yes |
| 40 | 100 | 1 | Tokyo | 100 | 100.0% | 1.000 | Yes |
| 41 | 98 | 3 | Munich | 95 | 96.9% | 0.940 | Yes |
| 42 | 98 | 1 | Lagos | 98 | 100.0% | 1.000 | Yes |
| 43 | 92 | 3 | New York | 90 | 97.8% | 0.957 | Yes |
| 44 | 90 | 5 | Seattle | 84 | 93.3% | 0.872 | Yes |
| 45 | 88 | 4 | Phoenix | 81 | 92.0% | 0.851 | Yes |
| 46 | 87 | 3 | Charlotte | 85 | 97.7% | 0.955 | Yes |
| 47 | 70 | 22 | Houston | 9 | 12.9% | 0.074 | No |

*Source:* Supplementary Data 1, sheet `03_clusters_kw_city`; computed from `impression_units/output/doc_bertopic/runs/best_mcs65_eom/document_topic_assignments.jsonl` (*n* = 5,952 documents; city field `city_name`).

**Notes:** a, Cluster identifiers are BERTopic IDs (0–47), excluding outliers (−1). b, Median dominant-city share = 98.2%; mean = 93.0%; 44 of 48 clusters are city-dominated. c, Cluster 47 is the most mixed (22 cities). Cluster 0 is mainly Abu Dhabi and Dubai; cluster 1 is mainly Melbourne and Sydney; cluster 4 is mainly Houston and Los Angeles.

**Supplementary Table 6 | LLM labels for the 48 clusters.** Each label and domain was produced from the ten leading c-TF-IDF keywords (not from city names). The dominant city is shown only as a diagnostic and was not an LLM input.

| Cluster ID | Dominant city | Share | LLM label | LLM domain | Top 5 c-TF-IDF keywords |
| --- | --- | --- | --- | --- | --- |
| 0 | Abu Dhabi | 45.6% | Smart Transportation Solutions | transport | smart search tool, cultural capital, grand mosque, public service series, coastal places |
| 1 | Melbourne | 52.4% | Cultural Art and Heritage | art | harbour bridge, traditional owners, international students, aboriginal people, royal botanic gardens |
| 2 | London | 97.8% | Financial District Dynamics | commerce | tower bridge, financial district, royal scot, local authorities, royal hotel |
| 3 | Paris | 94.3% | Iconic Architectural Landmarks | art | gothic architecture, grand palais, art museum, panoramic views, royal residence |
| 4 | Houston | 55.0% | Diverse Urban Communities | food | medical center, museum district, diverse city, public works, historic district |
| 5 | Lima | 99.4% | Colonial Heritage Sites | heritage | historic center, colonial architecture, street art, art galleries, gastronomic capital |
| 6 | Milan | 90.8% | Cultural Art Institutions | heritage | art galleries, gothic cathedral, cathedral square, famous opera houses, ancient art |
| 7 | Lisbon | 98.5% | Historic Urban Landscapes | art | narrow streets, art architecture, street art, public transport, historic center |
| 8 | Miami | 86.4% | International Cultural Hubs | art | international banks, international trade, international airport, stunning ocean views, beautiful beaches |
| 9 | Prague | 99.2% | Jewish Historical Heritage | heritage | jewish quarter, jewish cemetery, baroque statues, royal palace, ancient castle |
| 10 | Singapore | 98.4% | Vibrant Food Markets | food | civic district, food centre, street food, indoor waterfall, heritage centre |
| 11 | Rome | 96.0% | Ancient Historical Sites | heritage | historic center, ancient ruins, public transport, ancient sites, jewish ghetto |
| 12 | Vancouver | 97.6% | Public Art and Markets | art | public market, downtown core, bridge park, street bridge, outdoor activities |
| 13 | Cairo | 91.9% | Islamic Cultural Heritage | art | islamic architecture, grand egyptian museum, ancient egypt, islamic world, digital government authority under |
| 14 | Berlin | 99.2% | Jewish Cultural Narratives | art | street art, street food, open-air gallery, public transport, art scene |
| 15 | Kuala Lumpur | 99.2% | Vibrant Street Food Scene | commerce | street food, iconic petronas twin towers, food street, royal selangor club, shopping mall |
| 16 | Vienna | 99.2% | Imperial Architectural Heritage | heritage | imperial apartments, public transport, imperial palace, museum quarter, baroque architecture |
| 17 | Barcelona | 97.5% | Culinary Experiences in Cities | food | gothic quarter, panoramic views, narrow streets, art museum, food scene |
| 18 | Stockholm | 100.0% | Royal Urban Landscapes | urban_form | royal palace, open-air museum, modern architecture, royal family, royal apartments |
| 19 | Seoul | 100.0% | Traditional Cultural Experiences | food | street food, traditional korean houses, traditional market, royal palace, smart city |
| 20 | Philadelphia | 93.2% | Cultural Diversity in Art | art | market street, historical park, financial field, municipal building, jewish history |
| 21 | Taipei | 99.1% | Commercial Urban Development | commerce | underground shopping mall, shopping district, creative park, residential towers, street food |
| 22 | Oslo | 98.3% | Modern and Historical Fusion | heritage | royal palace, public transport, panoramic views, modern architecture, medieval castle |
| 23 | Santiago | 98.3% | Cultural Centers and Markets | food | street art, historic center, coastal range, panoramic views, panoramic view |
| 24 | Geneva | 99.1% | International Urban Connectivity | transport | international red cross, international museum, public transport, international city, international committee |
| 25 | São Paulo | 99.1% | Cultural Markets and Diversity | art | municipal market, street art, historic center, municipal theatre, cultural centers |
| 26 | Copenhagen | 100.0% | Culinary and Cultural Fusion | food | royal family, christian andersen, street food, modern architecture, shopping street |
| 27 | Istanbul | 100.0% | Historic Bazaar Experiences | food | grand bazaar, historic peninsula, cultural heritage, art galleries, shopping mall |
| 28 | Dublin | 98.2% | Cultural Vibrancy and Heritage | heritage | church cathedral, iconic landmarks, traditional music, lively pubs, bustling city |
| 29 | Boston | 99.1% | Public Green Spaces | nature_park | public garden, public park, public school, park street, public library |
| 30 | Helsinki | 100.0% | Public Art and Architecture | art | market square, public saunas, public transport, grand duchy, public sauna |
| 31 | Toronto | 98.1% | Contemporary Art and Culture | art | royal ontario museum, art gallery, downtown core, art galleries, public transit |
| 32 | Atlanta | 98.1% | Green Urban Spaces | nature_park | historical park, international airport, green spaces, historic site, historic district |
| 33 | Hong Kong | 100.0% | Heritage and Commerce Blend | heritage | temple street, street food, shopping mall, international finance, cosmopolitan city |
| 34 | Budapest | 100.0% | Cultural Landmarks and Heritage | heritage | jewish quarter, famous thermal baths, panoramic views, public transport, stunning architecture |
| 35 | Riyadh | 98.1% | Modern Urban Development | urban_form | financial district metro station, financial district, urban development, modern skyscrapers, modern architecture |
| 36 | Brussels | 100.0% | Royal Museums and Culture | art | grand place, royal museum, royal palace, royal museums, street art |
| 37 | Tel Aviv | 99.0% | Modern Urban Skylines | urban_form | downtown cityscape skyline skyscraper, ancient port city, beach promenade, expensive city, modern skyscrapers israel |
| 38 | Chicago | 98.0% | Art and Cultural Festivals | heritage | park district, public art, historical society, iconic architecture, art museums |
| 39 | Madrid | 97.0% | Royal Heritage and Culture | art | royal palace, art museums, royal family, stunning architecture, art galleries |
| 40 | Tokyo | 100.0% | Imperial Cultural Heritage | heritage | imperial palace, art galleries, pedestrian crossing, traditional japanese, imperial court |
| 41 | Munich | 96.9% | Cultural Experiences and Delicacies | transport | famous beer gardens, cultural treasures, charming caf, local delicacies, baroque landmarks |
| 42 | Lagos | 100.0% | Commercial Urban Spaces | commerce | cathedral church, commercial office buildings, commercial office tower surrounded, commercial office towers, commercial office towers alongside |
| 43 | New York | 97.8% | Diverse Urban Experiences | transport | modern art, financial district, diverse city, downtown manhattan, square park |
| 44 | Seattle | 93.3% | Public Transport and Art | transport | art museum, music scene, indoor galleries, public transit, green lake |
| 45 | Phoenix | 92.0% | International Travel Dynamics | transport | harbor airport, international airport, municipal park, sunny winter day, downtown skyline |
| 46 | Charlotte | 97.7% | Nature and Urban Life | nature_park | beautiful countryside, local organizations, urban amenities, outdoor activities, local events |
| 47 | Houston | 12.9% | Travel and Cultural Experiences | transport | popular airlines, popular destinations, expensive month, international airport, popular airlines flying |

*Source:* Supplementary Data 1, sheet `04_llm_named_48`; `impression_units/output/pipeline/runs/down_v2/02_merged/topics_named.csv`; model `gpt-4o-mini`, temperature 0.1, as recorded in `02_merged/report.json`.

**Notes:** a, Domain vocabulary is that imposed by the merge policy (`transport`, `food`, `heritage`, `art`, `nature_park`, `commerce`, `urban_form`). b, Some labels are poorly aligned with the keyword list (for example, cluster 0, keywords including `grand mosque` and `cultural capital`, labelled “Smart Transportation Solutions”, domain `transport`). Such domain errors block later same-domain merges.

**Supplementary Table 7 | Accepted LLM merge steps and selection of 37 topics.** One pair was merged per iteration, and only within a domain. Merging stopped when no remaining pair shared a domain. The selected representation has 37 topics. A protocol ceiling of 25 was listed in the configuration but was not binding.

| Step | Topics before | Topics after | Source cluster IDs (A) | Source cluster IDs (B) | Domain constraint | New label | Model reason (verbatim) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 48 | 47 | 1 | 3 | art | Cultural and Architectural Heritage | Both topics focus on significant cultural and architectural elements that define a city's artistic identity. |
| 2 | 47 | 46 | 6 | 5 | heritage | Cultural and Colonial Heritage | Both topics focus on cultural and historical aspects of heritage with overlapping phrases like 'art galleries' and 'street art'. |
| 3 | 46 | 45 | 5,6 | 16 | heritage | Cultural and Architectural Heritage | Both topics focus on architectural heritage with an emphasis on cultural and historical significance. |
| 4 | 45 | 44 | 5,6,16 | 22 | heritage | Cultural and Architectural Heritage | Both topics focus on cultural and architectural heritage with overlapping phrases and themes. |
| 5 | 44 | 43 | 5,6,16,22 | 9 | heritage | Cultural and Historical Heritage | Both topics focus on cultural and historical aspects of heritage with overlapping phrases and themes. |
| 6 | 43 | 42 | 5,6,9,16,22 | 34 | heritage | Cultural and Historical Heritage | Both topics focus on cultural and historical heritage with overlapping phrases and themes. |
| 7 | 42 | 41 | 5,6,9,16,22,34 | 11 | heritage | Cultural and Historical Heritage | Both topics focus on historical and cultural aspects of cities, emphasizing heritage and ancient sites. |
| 8 | 41 | 40 | 5,6,9,11,16,22,34 | 33 | heritage | Cultural Heritage and Commerce | Both topics focus on cultural and historical aspects of heritage, with overlapping phrases related to cultural heritage and historic areas. |
| 9 | 40 | 39 | 5,6,9,11,16,22,33,34 | 40 | heritage | Cultural Heritage and Imperial Legacy | Both topics focus on cultural heritage and historical architecture, making them redundant. |
| 10 | 39 | 38 | 5,6,9,11,16,22,33,34,40 | 28 | heritage | Cultural Heritage and Vibrancy | Both topics emphasize cultural heritage and historical significance in urban settings. |
| 11 | 38 | 37 | 5,6,9,11,16,22,28,33,34,40 | 38 | heritage | Cultural Heritage and Festivals | Both topics focus on cultural heritage and vibrant experiences in urban settings. |

*Source:* Supplementary Data 1, sheet `05_merge_history`; `impression_units/output/pipeline/runs/down_v2/02_merged/merge_history.jsonl`; stop rule in `02_merged/report.json` (`stop_reason` = no valid same-domain merge; last rejected pair `heritage` versus `art`).

**Notes:** a, Reasons are the model’s English justifications, quoted without editing. b, Steps 2–11 successively absorb heritage clusters into one growing topic (final topic 0 in Supplementary Table 8). Step 1 merges art clusters 1 and 3 (Melbourne/Sydney and Paris). c, Thirty-seven is the selected *K* under the same-domain stopping rule; 25 was a non-binding protocol ceiling.

**Supplementary Table 8 | Lineage of the 37 topics used downstream.** Final IDs are those in `topics_merged.csv` and in the `k37_down_v2` figures. “Source clusters” counts how many of the original 48 BERTopic clusters were absorbed.

| Final ID | Final label | Domain | Source clusters | BERTopic IDs absorbed | Dominant city of each source cluster | Top keywords after merge |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Cultural Heritage and Festivals | heritage | 11 | 5, 6, 9, 11, 16, 22, 28, 33, 34, 38, 40 | 5:Lima; 6:Milan; 9:Prague; 11:Rome; 16:Vienna; 22:Oslo; 28:Dublin; 33:Hong Kong; 34:Budapest; 38:Chicago; 40:Tokyo | gothic cathedral, colonial architecture, historic center, cultural heritage, traditional music, stunning architecture, iconic architecture, music festival |
| 1 | Cultural and Architectural Heritage | art | 2 | 1, 3 | 1:Melbourne; 3:Paris | harbour bridge, traditional owners, gothic architecture, grand palais, art museum, iconic eiffel tower, street art, panoramic views, cultural capital |
| 2 | Historic Urban Landscapes | art | 1 | 7 | 7:Lisbon | narrow streets, art architecture, street art, public transport, historic center, contemporary art, panoramic views, public transportation, iconic sights, historic trams |
| 3 | Smart Transportation Solutions | transport | 1 | 0 | 0:Abu Dhabi | smart search tool, cultural capital, grand mosque, public service series, coastal places, cultural property, royal caribbean pep boys, shopping festival, unique forms, international airport |
| 4 | Historic Bazaar Experiences | food | 1 | 27 | 27:Istanbul | grand bazaar, historic peninsula, cultural heritage, art galleries, shopping mall, public transport, trendy cafes, street food, historic areas, grand mosque |
| 5 | Culinary and Cultural Fusion | food | 1 | 26 | 26:Copenhagen | royal family, christian andersen, street food, modern architecture, shopping street, public transport, pedestrian streets, food market, food markets, christian andersen fairy tale |
| 6 | Culinary Experiences in Cities | food | 1 | 17 | 17:Barcelona | gothic quarter, panoramic views, narrow streets, art museum, food scene, public transport, famous street, food market, street food, stunning architecture |
| 7 | Islamic Cultural Heritage | art | 1 | 13 | 13:Cairo | islamic architecture, grand egyptian museum, ancient egypt, islamic world, digital government authority under, ancient history, royal commission, islamic art, cultural life, modern egypt |
| 8 | Vibrant Street Food Scene | commerce | 1 | 15 | 15:Kuala Lumpur | street food, iconic petronas twin towers, food street, royal selangor club, shopping mall, street market, vibrant capital, bustling streets, stunning views, international airport |
| 9 | Royal Heritage and Culture | art | 1 | 39 | 39:Madrid | royal palace, art museums, royal family, stunning architecture, art galleries, royal palaces, private collection, green oasis, lively atmosphere, narrow streets |
| 10 | Public Art and Markets | art | 1 | 12 | 12:Vancouver | public market, downtown core, bridge park, street bridge, outdoor activities, art gallery, historic site, diverse cities, stunning views, public transportation |
| 11 | Cultural Markets and Diversity | art | 1 | 25 | 25:São Paulo | municipal market, street art, historic center, municipal theatre, cultural centers, financial center, art galleries, cultural diversity, art museum, cultural center |
| 12 | Jewish Cultural Narratives | art | 1 | 14 | 14:Berlin | street art, street food, open-air gallery, public transport, art scene, art galleries, jewish victims, open-air art gallery, jewish museum, historical events |
| 13 | Royal Urban Landscapes | urban_form | 1 | 18 | 18:Stockholm | royal palace, open-air museum, modern architecture, royal family, royal apartments, panoramic view, public transport, narrow cobblestone streets, famous silhouettes, historic buildings |
| 14 | Traditional Cultural Experiences | food | 1 | 19 | 19:Seoul | street food, traditional korean houses, traditional market, royal palace, smart city, culture park, traditional korean architecture, cultural heritage, public spaces, panoramic views |
| 15 | Cultural Centers and Markets | food | 1 | 23 | 23:Santiago | street art, historic center, coastal range, panoramic views, panoramic view, financial district, cultural center, art galleries, modern architecture, street food |
| 16 | Vibrant Food Markets | food | 1 | 10 | 10:Singapore | civic district, food centre, street food, indoor waterfall, heritage centre, panoramic views, street art, tropical climate, cultural heritage, public holidays |
| 17 | Financial District Dynamics | commerce | 1 | 2 | 2:London | tower bridge, financial district, royal scot, local authorities, royal hotel, underground station, royal exchange, urban hub catering equally, shopping centre, financial centre |
| 18 | International Cultural Hubs | art | 1 | 8 | 8:Miami | international banks, international trade, international airport, stunning ocean views, beautiful beaches, civic center, international university, tourism hub, art museum, clean streets |
| 19 | Public Art and Architecture | art | 1 | 30 | 30:Helsinki | market square, public saunas, public transport, grand duchy, public sauna, art museum, art galleries, neoclassical architecture, public transportation, modern architecture |
| 20 | Royal Museums and Culture | art | 1 | 36 | 36:Brussels | grand place, royal museum, royal palace, royal museums, street art, grand place grote markt, beautiful squares, municipal administration, public transport, royal library |
| 21 | International Urban Connectivity | transport | 1 | 24 | 24:Geneva | international red cross, international museum, public transport, international city, international committee, panoramic views, cosmopolitan city, beautiful parks, iconic jet, international diplomacy |
| 22 | Contemporary Art and Culture | art | 1 | 31 | 31:Toronto | royal ontario museum, art gallery, downtown core, art galleries, public transit, international film festival tiff, contemporary art, clean drinking water, multicultural cities, unique destination |
| 23 | Modern Urban Skylines | urban_form | 1 | 37 | 37:Tel Aviv | downtown cityscape skyline skyscraper, ancient port city, beach promenade, expensive city, modern skyscrapers israel, medical center, urban architecture, downtown israel, modern illuminated skyscrapers, residential apartment buildings |
| 24 | Modern Urban Development | urban_form | 1 | 35 | 35:Riyadh | financial district metro station, financial district, urban development, modern skyscrapers, modern architecture, financial district plaza, sunny facades king abdullah, modern city center, royal commission, centre tower |
| 25 | Diverse Urban Communities | food | 1 | 4 | 4:Houston | medical center, museum district, diverse city, public works, historic district, affordable housing, christian school, public media, historic site, diverse communities |
| 26 | Public Green Spaces | nature_park | 1 | 29 | 29:Boston | public garden, public park, public school, park street, public library, global pioneer, historic sites, green line, historic district, historic places |
| 27 | Commercial Urban Development | commerce | 1 | 21 | 21:Taipei | underground shopping mall, shopping district, creative park, residential towers, street food, international airport tpe, colonial period, commercial districts, colonial government, cultural office |
| 28 | Cultural Experiences and Delicacies | transport | 1 | 41 | 41:Munich | famous beer gardens, cultural treasures, charming caf, local delicacies, baroque landmarks, beautiful blend, bicycle mesmerized, bustling viktualienmarkt beer garden, cosmopolitan vibe while still, diverse locals |
| 29 | Cultural Diversity in Art | art | 1 | 20 | 20:Philadelphia | market street, historical park, financial field, municipal building, jewish history, historic square mile, suburban station, street art, food scene, art museums |
| 30 | Commercial Urban Spaces | commerce | 1 | 42 | 42:Lagos | cathedral church, commercial office buildings, commercial office tower surrounded, commercial office towers, commercial office towers alongside, commercial offices stand, commercial street traders, crowded area amid, crowded oshodi market, crowded parking lot |
| 31 | Green Urban Spaces | nature_park | 1 | 32 | 32:Atlanta | historical park, international airport, green spaces, historic site, historic district, downtown connector, downtown midtown, international airport atl, transportation hub, green tomatoes |
| 32 | Public Transport and Art | transport | 1 | 44 | 44:Seattle | art museum, music scene, indoor galleries, public transit, green lake, local duwamish, outdoor adventures, international airport, public transportation, educational opportunities |
| 33 | Diverse Urban Experiences | transport | 1 | 43 | 43:New York | modern art, financial district, diverse city, downtown manhattan, square park, grand central station, bridge park, public library, grand european tour capitals, scenic shores |
| 34 | Nature and Urban Life | nature_park | 1 | 46 | 46:Charlotte | beautiful countryside, local organizations, urban amenities, outdoor activities, local events, financial hub, street festival, music food, financial center, international airport |
| 35 | International Travel Dynamics | transport | 1 | 45 | 45:Phoenix | harbor airport, international airport, municipal park, sunny winter day, downtown skyline, downtown cityscape skyline skyscrapers, downtown scottsdale arizona usa, public transit service, affordable housing project management, international airport budget |
| 36 | Travel and Cultural Experiences | transport | 1 | 47 | 47:Houston | popular airlines, popular destinations, expensive month, international airport, popular airlines flying, expensive flights, affordable bus tickets, international cards, affordable options, jewish holidays such |

*Source:* Supplementary Data 1, sheet `06_lineage_37`; `impression_units/output/pipeline/runs/down_v2/02_merged/topics_merged.csv`; `topic_lineage.json` in the same folder.

**Notes:** a, Final topics 0 and 1 are the only merged topics (11 and 2 source clusters). The remaining 35 topics are renamed single clusters. b, Dominant cities of sources of final topic 0: Lima, Milan, Prague, Rome, Vienna, Oslo, Dublin, Hong Kong, Budapest, Chicago, Tokyo.

**Supplementary Table 9 | Keywords shared across cluster top-10 lists.** A keyword is listed when it occurs in the ten-word representation of at least three of the 48 clusters. High recurrence indicates generic phrasing rather than a cluster-specific theme.

| Keyword (in a cluster top-10 list) | No. of clusters |
| --- | --- |
| public transport | 14 |
| panoramic views | 11 |
| street food | 11 |
| international airport | 10 |
| art galleries | 10 |
| street art | 9 |
| royal palace | 7 |
| art museum | 6 |
| cultural heritage | 6 |
| modern architecture | 6 |
| historic center | 5 |
| financial district | 4 |
| modern art | 4 |
| public transportation | 4 |
| art museums | 4 |
| stunning architecture | 4 |
| historic site | 3 |
| historic district | 3 |
| art gallery | 3 |
| narrow streets | 3 |
| outdoor activities | 3 |
| shopping mall | 3 |
| royal family | 3 |

*Source:* Supplementary Data 1, sheet `08_shared_keywords`; computed from the ten leading c-TF-IDF terms in `topics.csv` of run `best_mcs65_eom_unit_ctfidf`.

## Supplementary Data

**Supplementary Data 1.** Excel workbook `k37_process_appendix.xlsx` containing the machine-readable tables used to build Supplementary Tables 1–9, including the full 40-row HDBSCAN scan and the 20-word keyword lists. Archived alongside this file at `research/reports/k37-process-appendix/` and, for the pipeline run, at `impression_units/output/pipeline/runs/down_v2/appendix_k37_process/`.

## Supplementary References

1. Grootendorst, M. BERTopic: neural topic modeling with a class-based TF-IDF procedure. Preprint at https://arxiv.org/abs/2203.05794 (2022).
2. McInnes, L., Healy, J. & Melville, J. UMAP: uniform manifold approximation and projection for dimension reduction. Preprint at https://arxiv.org/abs/1802.03426 (2018).
3. McInnes, L., Healy, J. & Astels, S. hdbscan: hierarchical density based clustering. *J. Open Source Softw.* **2**, 205 (2017).
4. Reimers, N. & Gurevych, I. Sentence-BERT: sentence embeddings using Siamese BERT-networks. In *Proc. 2019 Conference on Empirical Methods in Natural Language Processing* 3982–3992 (ACL, 2019).
