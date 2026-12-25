import copy
import re
import unittest

from app_factory import create_test_app

from data import MODELS, PROJECT_PRESETS, QUALITY_DOMAIN_LABELS, required_quality
from placement import _model_serves_project
from state import PlannerState, _add_project_from_preset, _normalize_use_case_def
from use_case_evidence import (
    USE_CASE_EVIDENCE,
    USE_CASE_RESEARCH_CAPTURED_AT,
    USE_CASE_SOURCES,
)
from web.helpers import use_case_detail_for


class UseCaseCatalogTests(unittest.TestCase):
    def test_catalog_is_expanded_and_scale_math_is_internally_consistent(self):
        self.assertGreaterEqual(len(PROJECT_PRESETS), 25)
        keys = [preset["key"] for preset in PROJECT_PRESETS]
        self.assertEqual(len(keys), len(set(keys)))

        for preset in PROJECT_PRESETS:
            with self.subTest(key=preset["key"]):
                expected = preset["scale_value"] * preset["scale_kind"]["token_multiplier"]
                self.assertAlmostEqual(preset["tokens_day"], expected)
                self.assertTrue(preset["scale_kind"]["formula"])
                self.assertTrue(preset["scale_hint"])
                self.assertGreaterEqual(preset["prefix_hit_rate"], 0.0)
                self.assertLessEqual(preset["prefix_hit_rate"], 1.0)

    def test_every_scenario_has_resolvable_dated_evidence(self):
        preset_keys = {preset["key"] for preset in PROJECT_PRESETS}
        self.assertEqual(set(USE_CASE_EVIDENCE), preset_keys)
        self.assertEqual(USE_CASE_RESEARCH_CAPTURED_AT, "2026-07-22")

        for key, evidence in USE_CASE_EVIDENCE.items():
            with self.subTest(key=key):
                self.assertIn(evidence["confidence"], {"low", "medium", "high"})
                self.assertTrue(evidence["assumption"])
                self.assertTrue(evidence["source_ids"])
                for source_id in evidence["source_ids"]:
                    self.assertIn(source_id, USE_CASE_SOURCES)

        for source_id, source in USE_CASE_SOURCES.items():
            with self.subTest(source=source_id):
                self.assertTrue(source["url"].startswith("https://"))
                self.assertTrue(source["title"])
                self.assertTrue(source["publisher"])
                self.assertTrue(source["published"])

    def test_every_preset_has_at_least_one_eligible_local_model(self):
        for preset in PROJECT_PRESETS:
            threshold = required_quality(
                preset["difficulty"],
                preset["min_success_rate"],
                quality_floor=preset.get("quality_floor", 0.0),
            )
            project = _add_project_from_preset(PlannerState(), preset["key"])
            eligible = [
                model
                for model in MODELS.values()
                if not model.hidden and _model_serves_project(model, project)
            ]
            with self.subTest(key=preset["key"], threshold=threshold):
                self.assertTrue(eligible)

    def test_evidence_is_hidden_after_edit_or_key_collision(self):
        canonical = _normalize_use_case_def(PROJECT_PRESETS[0])
        self.assertTrue(use_case_detail_for(canonical).get("source_ids"))

        edited = copy.deepcopy(canonical)
        edited["wtp_per_m"] += 1.0
        self.assertEqual(use_case_detail_for(edited), {})

        collision = copy.deepcopy(canonical)
        collision["name"] = "Imported custom definition"
        self.assertEqual(use_case_detail_for(collision), {})

    def test_use_case_page_renders_evidence_and_new_presets(self):
        response = create_test_app().test_client().get("/use-cases")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Evidence &amp; assumptions", response.data)
        self.assertIn(b"Invoice &amp; claims extraction", response.data)
        self.assertIn(b"illustrative large-enterprise scenarios", response.data)
        self.assertIn(b"Prefix reuse", response.data)
        self.assertIn(b"empirical", response.data)
        self.assertIn(b"Meeting &amp; call transcription", response.data)
        self.assertIn(b"Search corpus indexing", response.data)
        self.assertIn(b"Ticket intent routing", response.data)
        self.assertIn(b"capacity only", response.data)

    def test_every_definition_has_one_row_and_a_complete_closed_editor(self):
        html = create_test_app().test_client().get("/use-cases").get_data(as_text=True)
        shared = {
            "name", "workload_kind", "capability", "scale_value", "scale_token_multiplier",
            "scale_model", "scale_unit", "scale_hint", "scale_formula", "wtp_per_m",
            "batch_eligible", "latent_jobs_day_m", "unlock_price_per_m",
        }  # fmt: skip
        by_kind = {
            "llm": {
                "difficulty_aa_index", "min_success_rate_pct", "quality_floor_pct", "in_pre",
                "out_pre",
                *(f"quality_weight_{domain}_pct" for domain in QUALITY_DOMAIN_LABELS),
            },
            "decision": {"task_primitive", "questions_per_request", "options_per_question"},
        }  # fmt: skip
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        for preset in PROJECT_PRESETS:
            key = preset["key"]
            with self.subTest(key=key):
                self.assertEqual(html.count(f'data-uc-row="{key}"'), 1)
                self.assertRegex(html, rf'<tr [^>]*id="uc-edit-{key}"[^>]* hidden>')
                fields = set(re.findall(rf'"key":"{key}","field":"(\w+)"', html))
                kind = preset.get("workload_kind", "llm")
                self.assertEqual(fields, shared | by_kind.get(kind, set()))


if __name__ == "__main__":
    unittest.main()
