
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from algorithm.minutiae import Minutia
from database.storage import get_fingerprint
from service.fingerprint_service import (
    enroll_fingerprint,
    verify_fingerprint,
    identify_fingerprint,
    list_enrollments,
    delete_enrollment
)


class TestFingerprintService(unittest.TestCase):

    def setUp(self):
        # Create an isolated SQLite database.
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.db_path = Path(self.temp_dir.name) / "test.db"

        self.template = [
            Minutia(20, 30, 0.2, "ending"),
            Minutia(80, 90, 0.8, "ending"),
            Minutia(140, 160, 1.2, "ending")
        ]

        # Mock image processing to test the service independently.
        load_patcher = patch(
            "service.fingerprint_service.load_fingerprint",
            return_value=object()
        )
        template_patcher = patch(
            "service.fingerprint_service.generate_template",
            return_value=self.template
        )

        self.mock_load = load_patcher.start()
        self.mock_generate = template_patcher.start()

        self.addCleanup(load_patcher.stop)
        self.addCleanup(template_patcher.stop)

    def test_enroll_fingerprint(self):
        fingerprint_id = enroll_fingerprint(
            "input.tif",
            "Finger 101",
            self.db_path
        )

        record = get_fingerprint(fingerprint_id, self.db_path)

        self.assertIsNotNone(record)
        self.assertEqual(record[1], "Finger 101")
        self.assertEqual(record[2], self.template)

    def test_verify_matching_fingerprint(self):
        fingerprint_id = enroll_fingerprint(
            "reference.tif",
            "Finger 101",
            self.db_path
        )

        accepted, score = verify_fingerprint(
            "input.tif",
            fingerprint_id,
            db_path=self.db_path
        )

        self.assertTrue(accepted)
        self.assertAlmostEqual(score, 1.0)

    def test_verify_nonexistent_fingerprint(self):
        with self.assertRaises(ValueError):
            verify_fingerprint(
                "input.tif",
                999,
                db_path=self.db_path
            )

    def test_identify_matching_fingerprint(self):
        fingerprint_id = enroll_fingerprint(
            "reference.tif",
            "Finger 101",
            self.db_path
        )

        identified_id, name, score = identify_fingerprint(
            "input.tif",
            db_path=self.db_path
        )

        self.assertEqual(identified_id, fingerprint_id)
        self.assertEqual(name, "Finger 101")
        self.assertAlmostEqual(score, 1.0)

    def test_identify_empty_database(self):
        identified_id, name, score = identify_fingerprint(
            "input.tif",
            db_path=self.db_path
        )

        self.assertIsNone(identified_id)
        self.assertIsNone(name)
        self.assertEqual(score, 0.0)

    def test_identify_unknown_fingerprint(self):
        enroll_fingerprint(
            "reference.tif",
            "Finger 101",
            self.db_path
        )

        # A template with incompatible minutiae types.
        self.mock_generate.return_value = [
            Minutia(20, 30, 0.2, "bifurcation")
        ]

        identified_id, name, score = identify_fingerprint(
            "unknown.tif",
            db_path=self.db_path
        )

        self.assertIsNone(identified_id)
        self.assertIsNone(name)
        self.assertEqual(score, 0.0)
        
    def test_list_enrollments(self):
        first_id = enroll_fingerprint(
            "first.tif", "Finger 101", self.db_path
        )
        second_id = enroll_fingerprint(
            "second.tif", "Finger 102", self.db_path
        )

        records = list_enrollments(self.db_path)

        self.assertEqual(
            records,
            [
                (first_id, "Finger 101"),
                (second_id, "Finger 102")
            ]
        )

    def test_list_empty_enrollments(self):
        records = list_enrollments(self.db_path)

        self.assertEqual(records, [])

    def test_delete_enrollment(self):
        fingerprint_id = enroll_fingerprint(
            "input.tif", "Finger 101", self.db_path
        )

        deleted = delete_enrollment(fingerprint_id, self.db_path)

        self.assertTrue(deleted)
        self.assertIsNone(get_fingerprint(fingerprint_id, self.db_path))
        self.assertEqual(list_enrollments(self.db_path), [])

    def test_delete_nonexistent_enrollment(self):
        deleted = delete_enrollment(999, self.db_path)

        self.assertFalse(deleted)

if __name__ == "__main__":
    unittest.main()
