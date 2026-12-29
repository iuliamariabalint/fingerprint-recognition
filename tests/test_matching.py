
import unittest
import numpy as np

from algorithm.minutiae import Minutia
from algorithm.matching import align_template
from algorithm.matching import (
    AlignedMinutia,
    align_template,
    match_minutiae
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

if __name__ == "__main__":
    unittest.main()
