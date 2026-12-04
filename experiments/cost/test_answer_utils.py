"""CPU regression tests for complete math answers and balanced boxed output."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference.inference_utils.answer_utils import compare_answers, extract_boxed_answer


class MathAnswerTests(unittest.TestCase):
    def assert_math_equal(self, gold, prediction, expected, dataset="math500"):
        result = compare_answers(gold, prediction, dataset)
        self.assertEqual(result[2], expected, result)

    def test_truncated_canary_answer_is_not_correct(self):
        self.assert_math_equal(
            r"\left(3, \frac{\pi}{2}\right)",
            "To convert the point (0,3), compute r = 3.\n"
            "The formula for the angle is:\n\\[ \\",
            False,
        )

    def test_signs_decimals_and_fractions_remain_distinct(self):
        for gold, prediction in (
            ("-3", "3"), ("1.2", "1.9"), ("0.1", "0.9"),
            (r"\frac{1}{2}", r"\frac{1}{3}"),
            (r"\frac{1}{23}", r"\frac{12}{3}"),
            ("12", "1 2"),
            ("12", "12.9"), ("12", "The question contains 12 but is unfinished."),
        ):
            with self.subTest(gold=gold, prediction=prediction):
                self.assert_math_equal(gold, rf"\boxed{{{prediction}}}", False)

    def test_complete_numeric_answers_use_exact_equality(self):
        for gold, prediction in (
            ("-3", "-3.000"), ("1.2", "1.2000"),
            (r"\frac{1}{2}", "0.5"), ("2/4", r"\frac{1}{2}"),
            (r"-\frac{1}{2}", "-0.5"), (r"\frac{-1}{2}", "-0.5"),
            ("1e-3", "0.001"), ("003", "+3"), ("1/3", "2/6"),
        ):
            with self.subTest(gold=gold, prediction=prediction):
                self.assert_math_equal(gold, rf"\boxed{{{prediction}}}", True)

    def test_tuples_require_every_component_in_order(self):
        gold = r"\left(3, \frac{\pi}{2}\right)"
        self.assert_math_equal(gold, r"\boxed{(3, \frac{\pi}{2})}", True)
        for prediction in ("3", r"(3, \pi)", r"(\frac{\pi}{2}, 3)", r"(3, \frac{\pi}{3})"):
            with self.subTest(prediction=prediction):
                self.assert_math_equal(gold, rf"\boxed{{{prediction}}}", False)

    def test_latex_structure_is_preserved(self):
        for gold, prediction in (
            (r"\sqrt{12}", r"\sqrt{1}2"),
            ("x^{12}", "x^{1}2"), ("p-q", "q-p"),
            (r"\text{a b}", r"\text{ab}"),
        ):
            with self.subTest(gold=gold, prediction=prediction):
                self.assert_math_equal(gold, rf"\boxed{{{prediction}}}", False)

    def test_math_delimiters_and_fraction_styles_are_formatting(self):
        self.assert_math_equal(r"$\dfrac{1}{2}$", r"\boxed{\(\tfrac{1}{2}\)}", True)
        self.assert_math_equal("p - q", "Final Answer: p-q", True)

    def test_empty_and_unfinished_answers_are_not_correct(self):
        for prediction in ("", r"\boxed{}", r"\boxed{3", r"\boxed{2} then \boxed{3",
                           "Final Answer: 3\nCorrection: \\boxed{4"):
            with self.subTest(prediction=prediction):
                self.assert_math_equal("3", prediction, False)

    def test_aime_does_not_match_partial_integers(self):
        for dataset in ("aime25", "math-ai/aime25", "aime26", "MathArena/aime_2026"):
            with self.subTest(dataset=dataset):
                self.assert_math_equal("12", r"\boxed{012}", True, dataset)
                self.assert_math_equal("12", r"\boxed{12.5}", False, dataset)
                self.assert_math_equal("12", r"\boxed{-12}", False, dataset)

    def test_other_dataset_scoring_is_preserved(self):
        self.assertTrue(compare_answers("B", "Final Choice: B", "medqa")[2])
        self.assertFalse(compare_answers("B", "Final Choice: C", "gpqa")[2])
        self.assertTrue(compare_answers("Paris", "paris", "bamboogle")[2])


class BoxedAnswerTests(unittest.TestCase):
    def test_nested_fraction_and_following_braces(self):
        text = r"\boxed{\frac{1}{\sqrt{2}}} followed by x^{3}"
        self.assertEqual(extract_boxed_answer(text), r"\frac{1}{\sqrt{2}}")

    def test_last_box_wins_even_when_it_contains_nested_braces(self):
        self.assertEqual(extract_boxed_answer(r"\boxed{1} then \boxed{\frac{2}{3}}"), r"\frac{2}{3}")

    def test_multiline_and_escaped_braces(self):
        self.assertEqual(extract_boxed_answer("\\boxed {\n\\frac{1}{2}\n}"), r"\frac{1}{2}")
        self.assertEqual(extract_boxed_answer(r"\boxed{\{1,2\}}"), r"\{1,2\}")

    def test_incomplete_last_box_does_not_reuse_an_earlier_answer(self):
        self.assertIsNone(extract_boxed_answer(r"\boxed{1} then \boxed{\frac{2}{3}"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
