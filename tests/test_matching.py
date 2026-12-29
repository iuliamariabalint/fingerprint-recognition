
import unittest
import numpy as np

from algorithm.minutiae import Minutia
from algorithm.matching import align_template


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


if __name__ == "__main__":
    unittest.main()
