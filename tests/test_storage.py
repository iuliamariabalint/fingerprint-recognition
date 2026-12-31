
import tempfile
import unittest
from pathlib import Path

from algorithm.minutiae import Minutia
from database.storage import (
    initialize_database,
    add_fingerprint,
    get_fingerprint,
    get_all_fingerprints,
    delete_fingerprint,
)


class TestFingerprintStorage(unittest.TestCase):

    def setUp(self):
        # Create an isolated database for each test.
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test.db"

        initialize_database(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_database_initialization(self):
        self.assertTrue(self.db_path.exists())

    def test_add_and_get_fingerprint(self):
        template = [
            Minutia(100, 150, 0.5, "ending"),
            Minutia(120, 180, 1.2, "bifurcation")
        ]

        fingerprint_id = add_fingerprint(
            "Test User",
            template,
            self.db_path
        )

        record = get_fingerprint(fingerprint_id, self.db_path)

        self.assertIsNotNone(record)

        record_id, name, loaded_template = record

        self.assertEqual(record_id, fingerprint_id)
        self.assertEqual(name, "Test User")
        self.assertEqual(loaded_template, template)

    def test_get_nonexistent_fingerprint(self):
        record = get_fingerprint(999, self.db_path)

        self.assertIsNone(record)


    def test_get_all_fingerprints(self):
        template = [
            Minutia(100, 150, 0.5, "ending")
        ]

        first_id = add_fingerprint("Person A", template, self.db_path)
        second_id = add_fingerprint("Person B", template, self.db_path)

        records = get_all_fingerprints(self.db_path)

        self.assertEqual(len(records), 2)
        self.assertEqual(records[0], (first_id, "Person A", template))
        self.assertEqual(records[1], (second_id, "Person B", template))


    def test_delete_fingerprint(self):
        template = [
            Minutia(100, 150, 0.5, "ending")
        ]

        fingerprint_id = add_fingerprint(
            "Test User",
            template,
            self.db_path
        )

        deleted = delete_fingerprint(fingerprint_id, self.db_path)

        self.assertTrue(deleted)
        self.assertIsNone(get_fingerprint(fingerprint_id, self.db_path))


    def test_delete_nonexistent_fingerprint(self):
        deleted = delete_fingerprint(999, self.db_path)

        self.assertFalse(deleted)



if __name__ == "__main__":
    unittest.main()
