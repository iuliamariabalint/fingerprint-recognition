
from pathlib import Path
from tempfile import TemporaryDirectory

from service.fingerprint_service import (
    enroll_fingerprint,
    verify_fingerprint,
    identify_fingerprint,
    list_enrollments,
    delete_enrollment
)


DATASET_DIR = Path("dataset/DB1_B")


def main():
    with TemporaryDirectory() as temporary_directory:
        db_path = Path(temporary_directory) / "test.db"

        # Enroll two fingerprint identities.
        first_id = enroll_fingerprint(
            DATASET_DIR / "101_1.tif",
            "Finger 101",
            db_path
        )

        second_id = enroll_fingerprint(
            DATASET_DIR / "102_1.tif",
            "Finger 102",
            db_path
        )

        print(f"Enrolled Finger 101 with ID: {first_id}")
        print(f"Enrolled Finger 102 with ID: {second_id}")

        # Verify a different impression of Finger 101.
        accepted, verification_score = verify_fingerprint(
            DATASET_DIR / "101_2.tif",
            first_id,
            db_path=db_path
        )

        print(f"\nVerification accepted: {accepted}")
        print(f"Verification score: {verification_score:.4f}")

        # Identify the same impression against both enrolled templates.
        identified_id, name, identification_score = identify_fingerprint(
            DATASET_DIR / "101_2.tif",
            db_path=db_path
        )

        print(f"\nIdentified ID: {identified_id}")
        print(f"Identified name: {name}")
        print(f"Identification score: {identification_score:.4f}")

        # List all enrolled identities.
        print("\n--- Enrolled Fingerprints ---")

        for record_id, name in list_enrollments(db_path):
            print(f"ID: {record_id}, Name: {name}")

        # Delete Finger 101 from the database.
        deleted = delete_enrollment(first_id, db_path)
        print(f"\nFinger 101 deleted: {deleted}")

        # Confirm that only Finger 102 remains enrolled.
        remaining = list_enrollments(db_path)
        print("Remaining enrollments:", remaining)

        assert remaining == [(second_id, "Finger 102")]

        # Verify that the deleted identity is no longer available.
        try:
            verify_fingerprint(
                DATASET_DIR / "101_2.tif",
                first_id,
                db_path=db_path
            )
        except ValueError:
            print("Deleted fingerprint cannot be verified: OK")
        else:
            raise AssertionError("Deleted fingerprint is still accessible.")

        # Identify Finger 102 using the remaining database record.
        identified_id, name, score = identify_fingerprint(
            DATASET_DIR / "102_2.tif",
            db_path=db_path
        )

        print(f"\nIdentification after deletion: {name}")
        print(f"Identification score: {score:.4f}")

        assert identified_id == second_id
        assert name == "Finger 102"

        print("\nEnd-to-end integration test passed.")


if __name__ == "__main__":
    main()
