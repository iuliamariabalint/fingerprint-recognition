
import unittest
import numpy as np

from algorithm.minutiae import Minutia
from algorithm.matching import align_template
from algorithm.matching import (
    AlignedMinutia,
    align_template,
    match_minutiae,
    calculate_similarity_score,
    compare_templates,
    verify_templates,
    identify_template
)

class TestGeometricAlignment(unittest.TestCase):

    def test_rotation_and_translation(self):
        # Create a simple template with two ridge endings.
        anchor = Minutia(
            x=100, y=100, theta=0.0, kind="ending"
        )
        second = Minutia(
            x=110, y=100, theta=0.0, kind="ending"
        )

        # Define the expected anchor after a 30-degree rotation
        # and a translation to position (120, 110).
        reference_anchor = Minutia(
            x=120,
            y=110,
            theta=float(np.deg2rad(30)),
            kind="ending"
        )

        aligned = align_template(
            [anchor, second],
            anchor,
            reference_anchor
        )

        # The input anchor must coincide with the reference anchor.
        self.assertAlmostEqual(aligned[0].x, 120.0)
        self.assertAlmostEqual(aligned[0].y, 110.0)

        # The second point must be rotated by 30 degrees.
        self.assertAlmostEqual(aligned[1].x, 128.660254, places=5)
        self.assertAlmostEqual(aligned[1].y, 115.0)

        # Its orientation must also be rotated.
        self.assertAlmostEqual(
            aligned[1].theta,
            np.deg2rad(30)
        )

class TestMinutiaeCorrespondence(unittest.TestCase):

    def test_one_to_one_matching(self):
        # Two input endings compete for the same reference minutia.
        aligned = [
            AlignedMinutia(100, 100, 0.0, "ending"),
            AlignedMinutia(103, 100, 0.0, "ending"),
            AlignedMinutia(200, 200, 0.5, "bifurcation")
        ]

        reference = [
            Minutia(101, 100, 0.0, "ending"),
            Minutia(200, 201, 0.5, "bifurcation")
        ]

        matches = match_minutiae(aligned, reference)

        # Each reference minutia can be matched only once.
        self.assertEqual(len(matches), 2)
        self.assertEqual(matches, [(0, 0), (2, 1)])

    def test_orientation_wraparound(self):
        # Orientations of 179 and 1 degrees differ by only 2 degrees.
        aligned = [
            AlignedMinutia(
                100, 100, np.deg2rad(179), "ending"
            )
        ]

        reference = [
            Minutia(
                101, 100, np.deg2rad(1), "ending"
            )
        ]

        matches = match_minutiae(
            aligned,
            reference,
            angle_threshold=np.deg2rad(5)
        )

        self.assertEqual(len(matches), 1)

    def test_different_types_do_not_match(self):
        aligned = [
            AlignedMinutia(100, 100, 0.0, "ending")
        ]

        reference = [
            Minutia(100, 100, 0.0, "bifurcation")
        ]

        matches = match_minutiae(aligned, reference)

        self.assertEqual(len(matches), 0)

class TestSimilarityScore(unittest.TestCase):

    def test_partial_match(self):
        # Calculate the score for two partially matching templates.
        score = calculate_similarity_score(20, 30, 25)

        self.assertAlmostEqual(score, 400 / 750)

    def test_perfect_match(self):
        # Identical template sizes with all minutiae matched.
        score = calculate_similarity_score(20, 20, 20)

        self.assertEqual(score, 1.0)

    def test_empty_template(self):
        # An empty template cannot produce a positive similarity score.
        score = calculate_similarity_score(0, 0, 20)

        self.assertEqual(score, 0.0)

    def test_invalid_match_count(self):
        # The number of matches cannot exceed either template size.
        with self.assertRaises(ValueError):
            calculate_similarity_score(15, 10, 20)

class TestTemplateMatching(unittest.TestCase):

    def test_identical_templates(self):
        # Identical templates should produce a perfect similarity score.
        template = [
            Minutia(100, 100, 0.0, "ending"),
            Minutia(130, 120, 0.5, "ending"),
            Minutia(110, 150, 1.0, "bifurcation")
        ]

        score = compare_templates(template, template)

        self.assertAlmostEqual(score, 1.0)

    def test_rotated_and_translated_templates(self):
        # Create two templates related by a 30-degree rotation
        # and a translation.
        input_template = [
            Minutia(10, 20, 0.0, "ending"),
            Minutia(20, 20, 0.0, "ending"),
            Minutia(10, 40, 0.2, "bifurcation")
        ]

        rotation = np.deg2rad(30)

        reference_template = [
            Minutia(100, 110, rotation, "ending"),
            Minutia(109, 115, rotation, "ending"),
            Minutia(90, 127, 0.2 + rotation, "bifurcation")
        ]

        score = compare_templates(
            input_template,
            reference_template,
            distance_threshold=2.0,
            angle_threshold=np.deg2rad(5)
        )

        self.assertAlmostEqual(score, 1.0)

    def test_incompatible_minutiae_types(self):
        # Templates containing only incompatible types cannot match.
        input_template = [
            Minutia(100, 100, 0.0, "ending")
        ]

        reference_template = [
            Minutia(100, 100, 0.0, "bifurcation")
        ]

        score = compare_templates(input_template, reference_template)

        self.assertEqual(score, 0.0)

    def test_empty_template(self):
        score = compare_templates([], [])

        self.assertEqual(score, 0.0)

class TestFingerprintVerification(unittest.TestCase):

    def test_accept_identical_templates(self):
        template = [
            Minutia(100, 100, 0.0, "ending"),
            Minutia(130, 120, 0.5, "bifurcation")
        ]

        accepted, score = verify_templates(
            template, template, threshold=0.095202
        )

        self.assertTrue(accepted)
        self.assertAlmostEqual(score, 1.0)

    def test_reject_incompatible_templates(self):
        input_template = [
            Minutia(100, 100, 0.0, "ending")
        ]

        reference_template = [
            Minutia(100, 100, 0.0, "bifurcation")
        ]

        accepted, score = verify_templates(
            input_template, reference_template, threshold=0.095202
        )

        self.assertFalse(accepted)
        self.assertEqual(score, 0.0)

class TestFingerprintIdentification(unittest.TestCase):

    def test_identify_correct_finger(self):
        # Create a fingerprint template with distinct minutiae.
        input_template = [
            Minutia(100, 100, 0.0, "ending"),
            Minutia(130, 120, 0.5, "ending"),
            Minutia(110, 150, 1.0, "bifurcation")
        ]

        # Provide two reference templates with different minutiae types.
        references = {
            "102": [
                Minutia(200, 200, 0.0, "bifurcation")
            ],
            "101": input_template
        }

        identity, score = identify_template(
            input_template,
            references,
            threshold=0.095202
        )

        self.assertEqual(identity, "101")
        self.assertAlmostEqual(score, 1.0)

    def test_unknown_fingerprint(self):
        # No reference contains a compatible minutia type.
        input_template = [
            Minutia(100, 100, 0.0, "ending")
        ]

        references = {
            "102": [
                Minutia(100, 100, 0.0, "bifurcation")
            ]
        }

        identity, score = identify_template(
            input_template,
            references,
            threshold=0.095202
        )

        self.assertIsNone(identity)
        self.assertEqual(score, 0.0)

    def test_empty_reference_collection(self):
        input_template = [
            Minutia(100, 100, 0.0, "ending")
        ]

        identity, score = identify_template(
            input_template,
            {},
            threshold=0.095202
        )

        self.assertIsNone(identity)
        self.assertEqual(score, 0.0)

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            identify_template(
                [],
                {},
                threshold=1.5
            )

if __name__ == "__main__":
    unittest.main()
