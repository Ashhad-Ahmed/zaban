"""CPU feature contract tests that do not need the large model dependencies."""
import importlib
import sys
import types
import unittest
from unittest.mock import patch

sys.modules.setdefault("ctranslate2", types.ModuleType("ctranslate2"))
transformers = types.ModuleType("transformers")
transformers.AutoTokenizer = object
sys.modules.setdefault("transformers", transformers)
pipeline = importlib.import_module("pipeline")


class FakePipe(pipeline.Pipe):
    def en_ur(self, sents, hypotheses=1):
        if hypotheses > 1:
            return [["اصل", "دوسرا", "دوسرا"] for _ in sents]
        return ["اصل" for _ in sents]

    def ur_en(self, sents, hypotheses=1):
        if hypotheses > 1:
            return [["First", "Second", "Second"] for _ in sents]
        return ["Back in English" for _ in sents]

    def en_roman(self, sents):
        return ["roman result" for _ in sents]

    def roman_en(self, sents):
        return ["English result" for _ in sents]

    def ur_roman(self, sents):
        return ["roman result" if value == "اصل" else "different words" for value in sents]


class PipelineFeatureTests(unittest.TestCase):
    def test_urdu_alternatives_and_meaning_check(self):
        result = FakePipe().run("Source sentence.", "en2ur", alternatives=True, review=True)
        self.assertEqual(result["cards"][0]["text"], "اصل")
        self.assertEqual(result["pairs"][0]["alternatives"], ["دوسرا"])
        self.assertEqual(result["pairs"][0]["back_translation"], "Back in English")

    def test_urdu_to_english_alternatives(self):
        result = FakePipe().run("اصل۔", "ur2en", alternatives=True)
        self.assertEqual(result["pairs"][0]["alternatives"], ["Second"])

    def test_roman_urdu_reverse_translation(self):
        result = FakePipe().run("Mera naam Ali hai.", "roman2en")
        self.assertEqual(result["cards"][0]["text"], "English result")
        self.assertEqual(result["pairs"][0]["roman"], "Mera naam Ali hai.")

    def test_roman_meaning_check(self):
        result = FakePipe().run("Hello.", "en2roman", review=True)
        self.assertEqual(result["pairs"][0]["back_translation"], "English result")

    def test_rejects_long_input_before_loading_models(self):
        with patch.object(pipeline, "split_sentences", return_value=["a"] * 61):
            with self.assertRaisesRegex(ValueError, "60 sentences"):
                FakePipe().run("a", "en2ur")

    def test_rejects_unsupported_option(self):
        with self.assertRaisesRegex(ValueError, "Alternative wording"):
            FakePipe().run("Hello", "roman2en", alternatives=True)

    def test_clear_cross_script_match_selects_better_beam(self):
        class RerankPipe(FakePipe):
            def en_ur(self, sents, hypotheses=1):
                return [["wrong name", "right name", "another name"] for _ in sents]

            def ur_roman(self, sents):
                return ["mera naam alehadgi hai", "mera naam ali hai", "something else"]

            def en_roman(self, sents):
                return ["mera naam ali hai" for _ in sents]

        result = RerankPipe().run("My name is Ali.", "en2ur", alternatives=True)
        self.assertEqual(result["cards"][0]["text"], "right name")
        self.assertTrue(result["pairs"][0]["cross_script_selection"])
        self.assertEqual(result["pairs"][0]["alternatives"], ["wrong name", "another name"])

    def test_mined_urdu_map_runs_without_torch(self):
        result = pipeline.Pipe().run("آج موسم بہت اچھا ہے۔", "ur2roman")
        self.assertTrue(result["cards"][0]["text"])
        self.assertTrue(result["pairs"][0]["roman"])

    def test_proper_noun_repair_and_roman_formatting(self):
        pipe = pipeline.Pipe()
        repaired = pipe._repair_proper_nouns(
            "My name is Ali and I live in Karachi.",
            "میرا نام علیحدگی ہے اور میں کراچی میں رہتا ہوں۔",
            "mera naam ali hai aur mein karachi mein rehta hon.",
        )
        self.assertIn("علی", repaired)
        self.assertNotIn("علیحدگی", repaired)
        formatted = pipeline._format_roman(
            "My name is Ali and I live in Karachi.",
            "mera naam ali hai aur mein karachi mein rehta hon.",
        )
        self.assertEqual(formatted, "Mera naam Ali hai aur mein Karachi mein rehta hon.")

    def test_roman_to_ur_script_and_voice_validation(self):
        pipe = pipeline.Pipe()
        ur_script = pipe.roman_to_ur_script("Mera naam Ali hai aur mein Karachi mein rehta hon.")
        self.assertIn("علی", ur_script)
        self.assertIn("کراچی", ur_script)
        with self.assertRaisesRegex(ValueError, "1,200"):
            pipe.tts("", "ur")
        with self.assertRaisesRegex(ValueError, "No audio"):
            pipe.stt(b"", "en2ur")


if __name__ == "__main__":
    unittest.main()
