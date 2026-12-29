"""Model-free tests for the optional cropped input profile."""
import csv
import json
import unittest
import sys
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from audit_handwriting_images import audit
from models.image_processing import CROPPED_INPUT, ORIGINAL_INPUT, prepare_image, is_uniform_image
from models.lmstudio import MODEL_IDS, MLXPromptVerifier
from experiments.web_experiment import create_run, execute_web_run, select_web_pairs, write_status


def sample(path):
    image = Image.new("RGB", (1349, 678), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(410, 320), (430, 298), (440, 335), (470, 310), (490, 340)], fill=(30, 70, 180), width=3)
    draw.line([(500, 300), (600, 330)], fill=(30, 70, 180), width=3)
    image.save(path)


def pair(pid, label, first="a.png", second="b.png"):
    return dict(pair_id=pid, pair_type="genuine" if label else "impostor",
                writer_1_id="A", writer_2_id="A" if label else "B",
                sample_1_id="a", sample_2_id="b", image_1_path=first,
                image_2_path=second, ground_truth=label)


class ImageQualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / "Database"
        self.db.mkdir()
        (self.root / "outputs").mkdir()
        sample(self.db / "a.png")
        sample(self.db / "b.png")
        Image.new("RGB", (1349, 678), "white").save(self.db / "blank.png")

    def test_crop_keeps_ink_and_original(self):
        path = self.db / "a.png"
        before = path.read_bytes()
        cropped = prepare_image(path, CROPPED_INPUT)
        self.assertLess(cropped.width, 896)
        self.assertLess(cropped.height, 400)
        self.assertIn((30, 70, 180), cropped.getdata())
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(prepare_image(path, ORIGINAL_INPUT).width, 896)

    def test_uniform_not_classified(self):
        with self.assertRaisesRegex(ValueError, "near-uniform"):
            prepare_image(self.db / "blank.png", CROPPED_INPUT)
        self.assertEqual(prepare_image(self.db / "blank.png", ORIGINAL_INPUT).width, 896)
        self.assertFalse(is_uniform_image(prepare_image(self.db / "a.png", CROPPED_INPUT)))

    def test_audit_does_not_modify_source(self):
        manifest = self.root / "outputs" / "dataset_samples.csv"
        manifest.write_text("sample_id,image_path,sample_type,status\na,a.png,handwriting,included\nb,blank.png,handwriting,included\nc,blank.png,signature,included\nd,missing.png,handwriting,included\n", encoding="utf-8")
        original = manifest.read_bytes()
        report, counts = audit(self.root)
        self.assertEqual(counts["near_uniform_image"], 1)
        self.assertEqual(counts["not_flagged"], 1)
        self.assertEqual(counts["unreadable_image"], 1)
        self.assertEqual(sum(counts.values()), 3)
        self.assertEqual(manifest.read_bytes(), original)
        self.assertTrue(report.is_file())

    def test_new_set_excludes_blank_preserves_balance(self):
        genuine = [pair("G-bad", 1, "blank.png"), pair("G-good", 1)]
        impostor = [pair("I-good", 0)]
        exclusions = []
        with patch("experiments.web_experiment.load_pairs", side_effect=[genuine, impostor]), patch(
            "experiments.web_experiment.random.Random.shuffle"
        ):
            selected = select_web_pairs(self.root, "fixed", 1, 1, input_format=CROPPED_INPUT, exclusions=exclusions)
        self.assertEqual([x["pair_id"] for x in selected], ["G-good", "I-good"])
        self.assertEqual(exclusions, [("G-bad", "near-uniform image")])

    def test_mlx_receives_cropped_images_once(self):
        generate = Mock(return_value=SimpleNamespace(
            text="Reason: Repeated matching constructions.\nSimilarity score: 82\nDecision: SAME",
            finish_reason="stop",
        ))
        template = Mock(return_value="formatted prompt")
        base = Mock()
        fake_mlx = SimpleNamespace(generate=generate)
        fake_prompt = SimpleNamespace(apply_chat_template=template)
        with patch.dict(sys.modules, {"mlx_vlm": fake_mlx, "mlx_vlm.prompt_utils": fake_prompt}):
            verifier = MLXPromptVerifier(base, "COT-ZS-007", CROPPED_INPUT)
            result = verifier.verify_pair(self.db / "a.png", self.db / "b.png")
            self.assertEqual(result["prediction"], 1)
            self.assertEqual(generate.call_count, 1)
            self.assertEqual(len(generate.call_args.args[3]), 2)
            self.assertLess(generate.call_args.args[3][0].width, 896)
            with self.assertRaisesRegex(ValueError, "near-uniform"):
                verifier.verify_pair(self.db / "blank.png", self.db / "b.png")
        self.assertEqual(generate.call_count, 1)

    def test_saved_set_keeps_blank_as_error(self):
        folder, status = create_run(self.root, "fixed", 1, 1, "qwen25", "COT-ZS-007",
                                    analysis_mode="single", input_format=CROPPED_INPUT)
        pairs = [pair("G1", 1), pair("I1", 0, "blank.png")]
        model_id = MODEL_IDS["qwen25"]
        calls = []
        def api(endpoint, *args, **kwargs):
            calls.append(endpoint)
            if endpoint == "models":
                return {"data": [{"id": model_id}]}
            return {"model": model_id, "choices": [{"finish_reason": "stop", "message": {"content":
                "Reason: Repeated matching constructions.\nSimilarity score: 82\nDecision: SAME"}}]}
        with patch("models.lmstudio.api", side_effect=api), patch(
            "excel_reports.excel_manager.export_prompt_history_excel"
        ):
            execute_web_run(self.root, folder, pairs, "fixed", Event(), lambda s: write_status(folder, s))
        self.assertEqual(calls, ["models", "chat/completions"])
        with (folder / "predictions.csv").open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 2)
        self.assertEqual([x["result"] for x in rows], ["correct", "error"])
        self.assertEqual(rows[1]["prediction"], "")
        self.assertIn("near-uniform", rows[1]["error"])
        self.assertTrue(all(x["input_format"] == CROPPED_INPUT for x in rows))
        status = json.loads((folder / "web_status.json").read_text())
        self.assertEqual(status["errors"], 1)
        self.assertEqual(status["state"], "completed")


if __name__ == "__main__":
    unittest.main()
