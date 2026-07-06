import unittest

from grade_sheet import Bubble, BubbleScore, grade_questions


def make_question_scores(ratios):
    return [
        BubbleScore(
            bubble=Bubble(question="1", choice=choice, x=0, y=0, radius=10),
            fill_ratio=ratio,
            filled=False,
        )
        for choice, ratio in ratios
    ]


class RelativeMarkDetectionTests(unittest.TestCase):
    def grade(self, ratios, expected_answer="D"):
        results = grade_questions({"1": make_question_scores(ratios)}, {"1": expected_answer})
        self.assertEqual(len(results), 1)
        return results[0]

    def test_selects_single_when_best_is_well_above_baseline_and_second(self):
        result = self.grade(
            [
                ("A", 0.04),
                ("B", 0.05),
                ("C", 0.06),
                ("D", 0.31),
                ("E", 0.05),
                ("F", 0.04),
                ("G", 0.06),
            ]
        )

        self.assertEqual(result["mark_status"], "single")
        self.assertEqual(result["answer"], "D")
        self.assertEqual(result["selected_marks"], "D")
        self.assertTrue(result["correct"])

    def test_marks_blank_when_all_choices_are_near_baseline(self):
        result = self.grade(
            [
                ("A", 0.04),
                ("B", 0.05),
                ("C", 0.06),
                ("D", 0.05),
                ("E", 0.07),
                ("F", 0.04),
                ("G", 0.05),
            ]
        )

        self.assertEqual(result["mark_status"], "blank")
        self.assertEqual(result["answer"], "")
        self.assertEqual(result["selected_marks"], "")
        self.assertFalse(result["correct"])

    def test_marks_multiple_when_best_and_second_are_close(self):
        result = self.grade(
            [
                ("A", 0.04),
                ("B", 0.29),
                ("C", 0.05),
                ("D", 0.27),
                ("E", 0.05),
                ("F", 0.04),
                ("G", 0.06),
            ]
        )

        self.assertEqual(result["mark_status"], "multiple")
        self.assertEqual(result["answer"], "x")
        self.assertEqual(result["selected_marks"], "B;D")
        self.assertFalse(result["correct"])


if __name__ == "__main__":
    unittest.main()
