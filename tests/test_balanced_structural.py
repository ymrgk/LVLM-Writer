"""Model-free checks for COT-ZS-007 and input inspection."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch, Mock
import csv
import json
import unittest

from PIL import Image

from check_pair_inputs import inspect_image, find_pair
from excel_reports.report_extras import collect_analysis, extract_fields
from experiments.web_experiment import create_run, execute_web_run, write_status
from prompting.registry import get_prompt, prompt_metadata, FAST_PROMPT_IDS
from prompting.cot.balanced_structural import BALANCED_STRUCTURAL_ID

SAME = "Reason: A and B share repeated open forms with natural variation.\nSimilarity score: 82\nDecision: SAME"
DIFFERENT = "Reason: A and B have recurring incompatible constructions.\nSimilarity score: 45\nDecision: DIFFERENT"
UNCERTAIN = "Reason: No usable handwriting in A.\nSimilarity score: N/A\nDecision: UNCERTAIN"

class BalancedStructuralTests(unittest.TestCase):
    def test_old_prompt_hashes_unchanged(self):
        for prompt_id, digest in {
            "COT-ZS-005": "c7780d46c3916e95c152919906f6368b84b425d43a26d7b7f4662a50a87c41b3",
            "COT-ZS-006": "1e1e844892cb35db3ee9c32c7a22bb5780bbb0ee5637f0ed2aeda05a5d6cd519",
        }.items():
            self.assertEqual(prompt_metadata(prompt_id)["prompt_sha256"], digest)
        self.assertIn(BALANCED_STRUCTURAL_ID, FAST_PROMPT_IDS)
        self.assertEqual(get_prompt(BALANCED_STRUCTURAL_ID)["max_tokens"],224)

    def test_score_does_not_change_prediction(self):
        parse = get_prompt(BALANCED_STRUCTURAL_ID)["parser"]
        self.assertEqual(parse(SAME),1)
        self.assertEqual(parse(DIFFERENT),0)
        self.assertEqual(parse(SAME.replace("82","10")),1)
        self.assertEqual(parse(DIFFERENT.replace("45","99")),0)
        self.assertEqual(parse(SAME.replace("82","N/A")),1)
        self.assertIsNone(parse(UNCERTAIN))
        self.assertIsNone(parse("Reason: same and different."))
        self.assertIsNone(parse("Decision: SAME\nDecision: DIFFERENT"))

    def test_reporting_preserves_actual_score(self):
        for raw, score in ((SAME,82),(DIFFERENT,45),(UNCERTAIN,None)):
            fields = extract_fields(raw)
            self.assertEqual(fields["similarity_score"],score)
        self.assertIsNone(extract_fields(SAME.replace("82","N/A"))["similarity_score"])

    def test_web_run_one_pass_even_with_extra_analysis_selected(self):
        for mode in ("single","supplementary"):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                db = root / "Database"
                db.mkdir()
                Image.new("RGB",(100,100),"white").save(db/"a.png")
                Image.new("RGB",(100,100),"black").save(db/"b.png")
                pairs = [
                    dict(pair_id="G1",pair_type="genuine",writer_1_id="A",writer_2_id="A",
                         sample_1_id="a",sample_2_id="b",image_1_path="a.png",image_2_path="b.png",ground_truth=1),
                    dict(pair_id="I1",pair_type="impostor",writer_1_id="A",writer_2_id="B",
                         sample_1_id="a",sample_2_id="b",image_1_path="a.png",image_2_path="b.png",ground_truth=0),
                    dict(pair_id="I2",pair_type="impostor",writer_1_id="A",writer_2_id="C",
                         sample_1_id="a",sample_2_id="b",image_1_path="a.png",image_2_path="b.png",ground_truth=0),
                ]
                folder,status = create_run(root,"fixed",1,2,"qwen25",BALANCED_STRUCTURAL_ID,analysis_mode=mode)
                model = Mock()
                model.verify_pair.side_effect = [
                    dict(prediction=1,raw_response=SAME),
                    dict(prediction=0,raw_response=DIFFERENT),
                    dict(prediction=None,raw_response=UNCERTAIN),
                ]
                with patch("experiments.web_experiment.LMStudioWriterVerifier",return_value=model), patch(
                    "experiments.web_experiment.collect_extra_analysis"
                ) as extra, patch("excel_reports.excel_manager.export_prompt_history_excel"):
                    execute_web_run(root,folder,pairs,"fixed",Event(),lambda s:write_status(folder,s))
                self.assertEqual(model.verify_pair.call_count,3)
                self.assertEqual(extra.call_count,0)
                with (folder/"predictions.csv").open(encoding="utf-8-sig") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([r["prediction"] for r in rows],["1","0",""])
                self.assertEqual([r["analysis_status"] for r in rows],["original_response","original_response","skipped"])
                self.assertEqual([r["similarity_score"] for r in collect_analysis(rows)],[82,45,None])
                self.assertEqual(json.loads((folder/"web_status.json").read_text())["state"],"completed")

    def test_inspection_is_descriptive(self):
        w = inspect_image(Image.new("RGB",(8,8),"white"))
        b = inspect_image(Image.new("RGB",(8,8),"black"))
        self.assertEqual(w["dark_pixels_percent"],0.0)
        self.assertEqual(b["dark_pixels_percent"],100.0)
        self.assertNotEqual(w["pixel_sha256"],b["pixel_sha256"])
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/"outputs"/"experiments"/"run"
            folder.mkdir(parents=True)
            (folder/"predictions.csv").write_text("pair_id,image_1_path,image_2_path\nI1,A.jpg,B.jpg\n",encoding="utf-8")
            self.assertEqual(find_pair(root,"run","I1")["image_2_path"],"B.jpg")
            with self.assertRaises(ValueError):
                find_pair(root,"../../../outside","I1")

if __name__ == "__main__":
    unittest.main()
