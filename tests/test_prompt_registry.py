"""Small tests for prompt IDs and existing parser outputs. Run: python3 -m unittest discover -s tests"""
import unittest
from prompting.registry import PROMPTS, get_prompt, prompt_metadata, resolve_prompt_id
from models.lmstudio import get_prompt_settings, model_metadata
from prompting.direct.zero_shot import ZERO_SHOT_PROMPT
from prompting.cot.zero_shot import COT_PROMPT, DETAILED_COT_PROMPT
from experiments.experiment_runner import make_prediction_row


class PromptTests(unittest.TestCase):
    def test_existing_prompts_are_unchanged(self):
        self.assertEqual(get_prompt("DIR-ZS-001")["text"], ZERO_SHOT_PROMPT)
        self.assertEqual(get_prompt("COT-ZS-001")["text"], COT_PROMPT)
        self.assertEqual(get_prompt("COT-ZS-002")["text"], DETAILED_COT_PROMPT)

    def test_old_names_still_resolve(self):
        self.assertEqual(resolve_prompt_id("zero_shot"), "DIR-ZS-001")
        self.assertEqual(resolve_prompt_id("zero_shot_cot"), "COT-ZS-001")
        self.assertEqual(resolve_prompt_id("zero_shot_detailed_cot"), "COT-ZS-002")

    def test_prompt_ids_and_hashes(self):
        self.assertEqual(len(PROMPTS), len(set(PROMPTS)))
        for prompt_id in PROMPTS:
            meta = prompt_metadata(prompt_id)
            self.assertEqual(meta["prompt_id"], prompt_id)
            self.assertEqual(len(meta["prompt_sha256"]), 64)
            self.assertTrue(meta["prompt_technique"])
            prompt, parser, version, max_tokens = get_prompt_settings(prompt_id)
            self.assertTrue(prompt)
            self.assertTrue(callable(parser))
            self.assertGreater(max_tokens, 0)

    def test_forensic_structured_cot_prompt(self):
        from prompting.registry import get_prompt_groups
        from prompting.cot.zero_shot import FORENSIC_STRUCTURED_COT_PROMPT
        record = get_prompt("COT-ZS-004")
        self.assertEqual(record["text"], FORENSIC_STRUCTURED_COT_PROMPT)
        self.assertEqual(record["technique"], "Zero-shot CoT")
        self.assertIn("COT-ZS-004", get_prompt_groups()["Zero-shot CoT"])
        self.assertIn("If the available evidence is insufficient, return UNCERTAIN.", record["text"])
        self.assertTrue(record["text"].endswith("Do not write anything after the final decision line."))
        parser = record["parser"]
        self.assertEqual(parser("Image A: x\nDecision: SAME"), 1)
        self.assertEqual(parser("Image A: x\nDecision: DIFFERENT"), 0)
        self.assertIsNone(parser("Image A: x\nDecision: UNCERTAIN"))
        self.assertIsNone(parser("Image A: x\nDecision: DIFFERENT\nextra"))

    def test_unavailable_prompt_not_exposed(self):
        with self.assertRaises(ValueError):
            get_prompt("FS-001")

    def test_zero_shot_response_does_not_invent_label(self):
        _, parser, _, _ = get_prompt_settings("DIR-ZS-002")
        self.assertEqual(parser("SAME"), 1)
        self.assertEqual(parser(" DIFFERENT "), 0)
        self.assertIsNone(parser("SAME or DIFFERENT"))

    def test_new_prediction_carries_prompt_id(self):
        pair = dict(pair_id="p1", pair_type="genuine", writer_1_id="A", writer_2_id="A",
                    sample_1_id="a", sample_2_id="b", image_1_path="a.jpg",
                    image_2_path="b.jpg", ground_truth=1)
        meta = model_metadata("qwen", "DIR-ZS-002")
        row = make_prediction_row("run", pair, prediction=1, **meta)
        self.assertEqual(row["prompt_id"], "DIR-ZS-002")
        self.assertEqual(row["ground_truth"], 1)


if __name__ == "__main__":
    unittest.main()
