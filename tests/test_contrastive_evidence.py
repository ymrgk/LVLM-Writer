"""Model-free checks for the new prompt, report and vision diagnostic."""
from types import ModuleType, SimpleNamespace
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

from models import lmstudio
from prompting.registry import get_prompt, prompt_metadata, FAST_PROMPT_IDS
from prompting.cot.contrastive_evidence import CONTRAST_PROMPT_ID
from excel_reports.report_extras import extract_fields
from diagnose_mlx_images import check_response, make_controls

SAME = "Reason: Both use the same distinctive open a shape.\nDecision: SAME\nSimilarity score: 85"
DIFFERENT = "Reason: A has open a forms, B has closed forms.\nDecision: DIFFERENT\nSimilarity score: 35"

class ContrastiveTests(unittest.TestCase):
    def test_existing_prompt_and_new_id(self):
        self.assertIn(CONTRAST_PROMPT_ID, FAST_PROMPT_IDS)
        self.assertEqual(prompt_metadata("COT-ZS-005")["prompt_sha256"],
            "c7780d46c3916e95c152919906f6368b84b425d43a26d7b7f4662a50a87c41b3")
        self.assertEqual(get_prompt(CONTRAST_PROMPT_ID)["max_tokens"], 224)

    def test_parser(self):
        parse = get_prompt(CONTRAST_PROMPT_ID)["parser"]
        self.assertEqual(parse(SAME), 1)
        self.assertEqual(parse(DIFFERENT), 0)
        self.assertIsNone(parse("Reason: same writing\nDecision: UNCERTAIN\nSimilarity score: N/A"))
        self.assertIsNone(parse("Reason: SAME or DIFFERENT\nSimilarity score: 85"))
        self.assertIsNone(parse("Decision: SAME\nDecision: DIFFERENT"))
        self.assertIsNone(parse("Decision: SAME or DIFFERENT"))
        self.assertEqual(parse("Reason: mentions SAME.\nDecision: DIFFERENT\nSimilarity score: invalid"), 0)

    def test_report_reads_decision_before_score(self):
        for response, decision, score in ((SAME,1,85),(DIFFERENT,0,35)):
            fields = extract_fields(response)
            self.assertEqual(fields["decision"], decision)
            self.assertEqual(fields["similarity_score"], score)
            self.assertTrue(fields["explanation"])

    def test_mlx_one_call_for_each_decision(self):
        with TemporaryDirectory() as tmp:
            a,b = make_controls(Path(tmp))
            mock = ModuleType("mlx_vlm")
            mock.generate = Mock()
            sub = ModuleType("mlx_vlm.prompt_utils")
            sub.apply_chat_template = Mock(return_value="formatted")
            base = SimpleNamespace(model=object(), processor=object(), config=object(), load_model=Mock())
            with patch.dict("sys.modules", {"mlx_vlm":mock, "mlx_vlm.prompt_utils":sub}):
                verifier = lmstudio.MLXPromptVerifier(base, CONTRAST_PROMPT_ID)
                for answer, expected in ((SAME,1),(DIFFERENT,0)):
                    mock.generate.reset_mock()
                    mock.generate.return_value = SimpleNamespace(text=answer, finish_reason="stop")
                    self.assertEqual(verifier.verify_pair(a,b)["prediction"], expected)
                    self.assertEqual(mock.generate.call_count, 1)
                    self.assertEqual(mock.generate.call_args.kwargs["max_tokens"], 224)
                    images = mock.generate.call_args.args[3]
                    self.assertEqual(len(images),2)
                    self.assertNotEqual(images[0].tobytes(),images[1].tobytes())
                mock.generate.return_value.finish_reason = "length"
                self.assertIsNone(verifier.verify_pair(a,b)["prediction"])

    def test_lmstudio_fast_limits(self):
        with TemporaryDirectory() as tmp:
            a,b = make_controls(Path(tmp))
            for model in ("qwen25","qwen35"):
                model_id = lmstudio.MODEL_IDS[model]
                verifier = lmstudio.LMStudioWriterVerifier(model_id, CONTRAST_PROMPT_ID)
                response = {"model":model_id, "choices":[{"message":{"content":DIFFERENT},"finish_reason":"stop"}]}
                with patch.object(lmstudio,"api",return_value=response) as api:
                    self.assertEqual(verifier.verify_pair(a,b)["prediction"],0)
                    self.assertEqual(api.call_count,1)
                    self.assertEqual(api.call_args.args[1]["max_tokens"],224)
                    self.assertEqual(api.call_args.kwargs["timeout"],120)

    def test_diagnostic_order_check(self):
        self.assertTrue(check_response("A: red square\nB: blue circle","RED SQUARE","BLUE CIRCLE"))
        self.assertFalse(check_response("A: red square\nB: red square","RED SQUARE","BLUE CIRCLE"))
        self.assertFalse(check_response("A: blue circle\nB: red square","RED SQUARE","BLUE CIRCLE"))

if __name__ == "__main__":
    unittest.main()
