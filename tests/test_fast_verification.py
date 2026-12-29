"""Model-free tests for the one-pass path. No dataset or model weights needed."""
import base64
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from PIL import Image

from models import lmstudio
from prompting.cot.fast_evidence import FAST_PROMPT_ID
from prompting.cot.contrastive_evidence import CONTRAST_PROMPT_ID
from prompting.registry import get_prompt
from experiments.web_experiment import create_run, execute_web_run, write_status
from excel_reports.report_extras import collect_analysis

SAME = "Reason: Matching distinctive loops and joins.\nSimilarity score: 85\nDecision: SAME"
DIFFERENT = "Reason: Different loops and joins, similar slant.\nSimilarity score: 25\nDecision: DIFFERENT"

NEW_SAME = "Reason: Both use matching distinctive open a forms.\nDecision: SAME\nSimilarity score: 85"
NEW_DIFFERENT = "Reason: A has open a forms while B has closed forms.\nDecision: DIFFERENT\nSimilarity score: 25"

class FastVerificationTests(unittest.TestCase):
    def make_images(self, root):
        db = root / "Database"
        db.mkdir()
        a, b = db / "a.png", db / "b.png"
        Image.new("RGB", (100, 100), "white").save(a)
        Image.new("RGB", (100, 100), "black").save(b)
        return a, b

    def test_parser(self):
        parser = get_prompt(FAST_PROMPT_ID)["parser"]
        self.assertEqual(parser(SAME), 1)
        self.assertEqual(parser(DIFFERENT), 0)
        self.assertIsNone(parser("Decision: UNCERTAIN"))
        self.assertIsNone(parser("SAME or DIFFERENT"))

    def test_lmstudio_sends_two_distinct_images_once(self):
        for model in ("qwen25", "qwen35"):
            with TemporaryDirectory() as tmp:
                a, b = self.make_images(Path(tmp))
                model_id = lmstudio.MODEL_IDS[model]
                verifier = lmstudio.LMStudioWriterVerifier(model_id, FAST_PROMPT_ID)
                payload = {"model": model_id,
                           "choices":[{"message":{"content":DIFFERENT}, "finish_reason":"stop"}]}
                with patch.object(lmstudio, "api", return_value=payload) as api:
                    self.assertEqual(verifier.verify_pair(a,b)["prediction"], 0)
                    self.assertEqual(api.call_count, 1)
                    body=api.call_args.args[1]
                    self.assertEqual(body["max_tokens"], 192)
                    self.assertEqual(api.call_args.kwargs["timeout"], 120)
                    content=body["messages"][0]["content"]
                    self.assertEqual(len(content), 3)
                    self.assertNotEqual(content[0]["image_url"]["url"],content[1]["image_url"]["url"])
                    self.assertEqual(content[2]["text"],get_prompt(FAST_PROMPT_ID)["text"])
                payload["choices"][0]["finish_reason"]="length"
                with patch.object(lmstudio,"api",return_value=payload):
                    self.assertIsNone(verifier.verify_pair(a,b)["prediction"])

    def test_mlx_uses_both_images_and_preserves_decision(self):
        with TemporaryDirectory() as tmp:
            a,b=self.make_images(Path(tmp))
            mock = ModuleType("mlx_vlm")
            mock.generate=Mock(return_value=SimpleNamespace(text=DIFFERENT,finish_reason="stop"))
            sub=ModuleType("mlx_vlm.prompt_utils")
            sub.apply_chat_template=Mock(return_value="formatted")
            base=SimpleNamespace(model=object(),processor=object(),config=object(),load_model=Mock())
            with patch.dict("sys.modules", {"mlx_vlm":mock,"mlx_vlm.prompt_utils":sub}):
                verifier=lmstudio.MLXPromptVerifier(base,FAST_PROMPT_ID)
                self.assertEqual(verifier.verify_pair(a,b)["prediction"],0)
                args=mock.generate.call_args.args
                self.assertEqual(len(args[3]),2)
                self.assertNotEqual(args[3][0].tobytes(), args[3][1].tobytes())
                self.assertEqual(mock.generate.call_args.kwargs["max_tokens"],192)
                self.assertEqual(sub.apply_chat_template.call_args.kwargs["num_images"],2)
                mock.generate.return_value.finish_reason="length"
                self.assertIsNone(verifier.verify_pair(a,b)["prediction"])

    def test_web_run_keeps_model_decisions_and_skips_second_pass(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.make_images(root)
            # Fake images and model responses test routing, not handwriting accuracy.
            pairs=[dict(pair_id="G1",pair_type="genuine",writer_1_id="A", writer_2_id="A",
                        sample_1_id="a",sample_2_id="b",image_1_path="a.png",image_2_path="b.png",ground_truth=1),
                   dict(pair_id="I1",pair_type="impostor",writer_1_id="A",writer_2_id="B",
                        sample_1_id="a",sample_2_id="b",image_1_path="a.png",image_2_path="b.png",ground_truth=0)]
            for prompt, mode, responses, expected_status, expected_calls in [
                (FAST_PROMPT_ID,"single",[(1,SAME),(0,DIFFERENT)],"original_response",0),
                (CONTRAST_PROMPT_ID,"single",[(1,NEW_SAME),(0,NEW_DIFFERENT)],"original_response",0),
                (CONTRAST_PROMPT_ID,"supplementary",[(1,NEW_SAME),(0,NEW_DIFFERENT)],"original_response",0),
                (FAST_PROMPT_ID,"supplementary",[(1,SAME),(0,DIFFERENT)],"original_response",0),
                ("DIR-ZS-001","single",[(1,"SAME"),(0,"DIFFERENT")],"disabled",0),
                ("DIR-ZS-001","supplementary",[(1,"SAME"),(0,"DIFFERENT")],"completed",2),
            ]:
                with self.subTest(prompt=prompt,mode=mode):
                    folder,status=create_run(root,"fixed",1,1,"qwen25",prompt,analysis_mode=mode)
                    fake=Mock()
                    fake.verify_pair.side_effect=[dict(prediction=p,raw_response=r) for p,r in responses]
                    with patch("experiments.web_experiment.LMStudioWriterVerifier",return_value=fake), patch(
                        "experiments.web_experiment.collect_extra_analysis",return_value={"analysis_status":"completed"}
                    ) as extra, patch("excel_reports.excel_manager.export_prompt_history_excel"):
                        execute_web_run(root,folder,pairs,"fixed",Event(),lambda s:write_status(folder,s))
                    self.assertEqual(fake.verify_pair.call_count,2)
                    self.assertEqual(extra.call_count,expected_calls)
                    with (folder/"predictions.csv").open(encoding="utf-8-sig") as file:
                        rows=list(csv.DictReader(file))
                    self.assertEqual([r["prediction"] for r in rows],["1","0"])
                    self.assertEqual([r["analysis_status"] for r in rows],[expected_status]*2)
                    self.assertEqual(json.loads((folder/"web_status.json").read_text())["state"],"completed")
                    if prompt in (FAST_PROMPT_ID, CONTRAST_PROMPT_ID):
                        analysis=collect_analysis(rows)
                        self.assertEqual([r["similarity_score"] for r in analysis],[85,25])
                        self.assertTrue(all(r["explanation"] for r in analysis))

if __name__=="__main__":
    unittest.main()
