import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from build_anchored_visibility import calibrate, read_batch
from extract_units import extract_units_from_text, load_city_names, page_id_of
from filter_units_modobj import is_boilerplate, load_city_parts
from page_type_filter import load_page_types, matched_page_type
from score_city_topics_from_units import blend_city, city_scores_from_pages, rank_weight
from select_best_unit_clustering import embedding_cache_key
from three_models.run_three_models import attach_visibility_and_overall, official_paths
from translate_pages_to_en import chunk_text, main as translate_main, needs_translation, page_key, translation_passed


class MethodTests(unittest.TestCase):
    def test_extract_bigrams_normalize_and_keep_generic_city_nouns(self):
        with tempfile.TemporaryDirectory() as temp:
            roster = Path(temp) / "cities.csv"
            roster.write_text("City\nMexico City\nCape Town\n", encoding="utf-8")
            cities = load_city_names(roster)
        pairs = extract_units_from_text(
            "Old town. Old towns. City walls. Historic museums. Historic than anything.",
            {"old", "historic"}, {"town", "towns", "city", "walls", "museums"},
            cities, set(), set(), set(), 2, 2,
        )
        self.assertEqual([unit for unit, _ in pairs], ["old town", "city wall", "historic museum"])
        parts = load_city_parts([{"city_name": "Cape Town"}])
        self.assertFalse(is_boilerplate("historic city", parts))
        self.assertTrue(is_boilerplate("beautiful city", parts))
        self.assertTrue(is_boilerplate("municipal government", parts))

    def test_classify_redirect_shell_by_title_and_detect_wrong_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            pages = Path(temp)
            url = "https://example.test/redirect"
            (pages / "C.jsonl").write_text(json.dumps({
                "city_id": "C", "rank": 1, "url": url, "text": "TITLE: Cheap flights to C TEXT: Listing."
            }) + "\n", encoding="utf-8")
            page_types = load_page_types(pages)
            self.assertEqual(matched_page_type(page_types, page_id_of("C", 1, url)), "flights")
            with self.assertRaisesRegex(SystemExit, "not found"):
                matched_page_type(page_types, "other")

    def test_translation_heuristics_and_cache_identity(self):
        self.assertTrue(needs_translation("這是一個城市。", "en", 0.85))
        self.assertTrue(needs_translation("Elle vous accompagne dans les rues avec une vue. " * 7, "en", 0.85))
        self.assertFalse(translation_passed("TITLE: Test", "", 0.85))
        self.assertFalse(translation_passed("TITLE: Test", "The translation.", 0.85))
        self.assertTrue(translation_passed("TITLE: Test", "TITLE: The translation.", 0.85))
        self.assertTrue(all(len(chunk) <= 64 for chunk in chunk_text("เมือง" * 50, 64)))
        self.assertNotEqual(
            page_key("C", "url", "en", "one", "model", "endpoint"),
            page_key("C", "url", "en", "two", "model", "endpoint"),
        )

    def test_translation_retry_is_resumable_and_keeps_crawl_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw"
            source.mkdir()
            page = {
                "city_id": "C", "url": "https://example.test/c", "language": "en",
                "text": "TITLE: 這是一個城市 TEXT: 這是一個城市。", "corpus_source": "local_language_crawl",
            }
            (source / "C.jsonl").write_text(json.dumps(page) + "\n", encoding="utf-8")
            out = root / "translated"
            args = ["translate", "--src-dir", str(source), "--out-dir", str(out), "--sleep", "0"]
            en = "TITLE: A city TEXT: There is a public square and a market in the city."
            with (
                patch.object(sys, "argv", args),
                patch("translate_pages_to_en.resolve_openai_settings", return_value=("fake", "https://example.test", "model")),
                patch("translate_pages_to_en.chat_text", side_effect=["", en]) as chat,
            ):
                translate_main()
                translate_main()
                self.assertEqual(chat.call_count, 2)
            record = json.loads((out / "pages" / "C.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((record["text"], record["corpus_source"]), (en, "local_language_crawl"))
            report = json.loads((out / "translate_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["stats"]["from_cache"], 1)

    def test_anchor_calibration_uses_positive_overlap_and_valid_dates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "01.csv").write_text("Time,Beijing,New York\nweek1,40,80\nweek2,40,80\n", encoding="utf-8")
            (root / "02.csv").write_text("Time,Beijing,Paris\nweek1,20,20\nweek2,20,NaN\n", encoding="utf-8")
            (root / "03.csv").write_text("Time,NYC,London\nweek1,20,10\nweek2,20,20\n", encoding="utf-8")
            batches = {path.name: read_batch(path) for path in root.glob("*.csv")}
            cities, factors, baseline = calibrate(batches, "Beijing", "first")
            self.assertEqual(baseline, "01.csv")
            self.assertEqual([row["k_b"] for row in factors], [1, 2, 4])
            self.assertEqual(cities["london"]["visibility_raw"], 60)
            self.assertEqual(cities["paris"]["t_last"], "week1")
            (root / "04.csv").write_text("Time,Unknown,Other\nweek1,40,80\n", encoding="utf-8")
            batches["04.csv"] = read_batch(root / "04.csv")
            with self.assertRaisesRegex(ValueError, "No positive overlap"):
                calibrate(batches, "Beijing", "first")

    def test_equal_source_blend_uses_rank_weights_within_source(self):
        base = {"city_id": "C", "city_name": "C"}
        en = city_scores_from_pages([
            {**base, "rank_weight": rank_weight(1), "theta_0": 1, "theta_1": 0},
            {**base, "rank_weight": rank_weight(3), "theta_0": 0, "theta_1": 1},
        ], [0, 1])["C"]
        loc = {"n_pages": 1, "scores": {0: 0, 1: 1}}
        scores, meta = blend_city(en, loc, [0, 1], "equal")
        self.assertAlmostEqual(scores[0], 1 / 3)
        self.assertAlmostEqual(sum(scores.values()), 1)
        self.assertEqual(meta["w_loc"], 0.5)
        self.assertEqual(blend_city(None, loc, [0, 1], "equal")[0], loc["scores"])

    def test_cache_identity_changes_when_same_size_contexts_change(self):
        first = [{"unit_text": "old town", "source_sentence": "An old town by the river."}]
        changed = [{**first[0], "source_sentence": "An old town beyond the mountains."}]
        self.assertNotEqual(
            embedding_cache_key(["old town"], first, {}),
            embedding_cache_key(["old town"], changed, {}),
        )

    def test_official_selection_rejects_ambiguity_and_visibility_is_required(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "01_oxford_a.csv").touch()
            self.assertEqual(official_paths(root, ["oxford"])["oxford"].name, "01_oxford_a.csv")
            (root / "01_oxford_b.csv").touch()
            with self.assertRaisesRegex(ValueError, "Expected one"):
                official_paths(root, ["oxford"])
        dims = [{"dimension_id": 1, "weight": 1}]
        scores = pd.DataFrame({"city_id": ["C"], "S_1": [0.8]})
        vis = pd.DataFrame({"city_id": ["C"], "visibility_raw": [2], "visibility_normalized": [0.5]})
        self.assertEqual(attach_visibility_and_overall(scores, vis, dims).loc[0, "overall_adjusted"], 0.4)
        with self.assertRaisesRegex(ValueError, "Missing or invalid visibility"):
            attach_visibility_and_overall(scores, vis.iloc[:0], dims)


@unittest.skipUnless(os.environ.get("OCW_RUN_MODEL_SMOKE") == "1", "requires the MiniLM model and UMAP")
class FullPipelineSmokeTest(unittest.TestCase):
    def test_expanded_pipeline_with_synthetic_corpus(self):
        families = [
            ("medieval", "ancient church and stone carvings beside the old monastery",
             "abbey arcade altar bridge basilica citadel cloister chapel colonnade cathedral church crypt "
             "fortress gallery gate temple mansion monastery museum palace plaza shrine statue theatre tomb"),
            ("electric", "rail and bus services carrying passengers across the metropolitan network",
             "carriage depot escalator ferry funicular gondola highway junction locomotive metro monorail "
             "motorway platform railway ramp shuttle station subway terminal tracks tram transit trolley tunnel viaduct"),
            ("green", "natural habitat with trees and flowers beside the forest and lake",
             "arboretum bay beach botanical canyon cascade forest garden gorge grove hill island lagoon lake "
             "meadow moor orchard park pond prairie rainforest reef river valley woodland"),
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trends = root / "trends"
            trends.mkdir()
            (trends / "direct.csv").write_text("Time,Beijing,London\nweek1,10,20\nweek2,10,20\n", encoding="utf-8")
            (trends / "indirect.csv").write_text("Time,London,Paris\nweek1,40,30\nweek2,40,30\n", encoding="utf-8")
            pages = root / "pages"
            pages.mkdir()
            names = ["Beijing", "London", "Paris"]
            roster = root / "cities.csv"
            roster.write_text("City,city_id\n" + "".join(f"{city},{city}\n" for city in names), encoding="utf-8")
            for idx, city in enumerate(names):
                rows = []
                for rank, (modifier, context, words) in enumerate(families * 2, 1):
                    body = ". ".join(f"The {modifier} {word} appears near {context}" for word in words.split())
                    rows.append({
                        "city_id": city, "city_name": city, "rank": rank, "language": "en",
                        "url": f"https://example.test/{city}/{rank}",
                        "corpus_source": "en_crawl" if (rank + idx) % 2 else "local_language_crawl",
                        "text": f"TITLE: City guide TEXT: {body}",
                    })
                rows.append({**rows[0], "rank": 7, "url": "https://booking.com/list",
                             "text": f"TITLE: Hotels in the city TEXT: {rows[0]['text']}"})
                (pages / f"{city}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            run_id = "synthetic_" + uuid4().hex
            command = [
                sys.executable, str(ROOT / "src/run_method_pipeline.py"),
                "--run-id", run_id, "--pages-dir", str(pages), "--cities", str(roster),
                "--trends-dir", str(trends), "--official-dir", str(ROOT / "data/official_scores"),
                "--offline-naming", "--mcs-min", "4", "--mcs-max", "12", "--mcs-step", "4",
            ]
            for stages in (["--to-stage", "filter"], ["--from-stage", "cluster"]):
                result = subprocess.run(command + stages, capture_output=True, text=True, encoding="utf-8")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            output = ROOT / "impression_units/output"
            down = output / "pipeline/runs" / run_id
            report = json.loads((output / "bertopic/runs" / run_id / "model_selection_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["shell_stats"]["n_pages_dropped_shell"], 3)
            for model in ("oxford", "kearney", "gcim"):
                with (down / "three_models" / model / "city_scores.csv").open(encoding="utf-8-sig", newline="") as f:
                    scores = list(csv.DictReader(f))
                self.assertEqual({row["city_name"] for row in scores}, set(names))
                for row in scores:
                    self.assertTrue(math.isclose(float(row["overall_adjusted"]),
                        float(row["overall_S"]) * float(row["visibility_normalized"]), abs_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
