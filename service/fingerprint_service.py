
from pathlib import Path

from algorithm.preprocessing import load_fingerprint
from algorithm.template import generate_template
from algorithm.matching import verify_templates, identify_template

from database.storage import (
    DATABASE_PATH,
    initialize_database,
    add_fingerprint,
    get_fingerprint,
    get_all_fingerprints,
    delete_fingerprint as delete_stored_fingerprint
)


DECISION_THRESHOLD = 0.095202


def enroll_fingerprint(
    image_path: str | Path,
    name: str,
    db_path: str | Path = DATABASE_PATH
) -> int:
    """Generate and store a fingerprint template."""

    if not name.strip():
        raise ValueError("Name cannot be empty.")

    initialize_database(db_path)

    image = load_fingerprint(str(image_path))
    template = generate_template(image)
    # Prevent duplicate enrollment of the same biometric template.
    for record_id, enrolled_name, stored_template in get_all_fingerprints(db_path):
        if template == stored_template:
            raise ValueError(
                f"This fingerprint is already enrolled as "
                f"'{enrolled_name}' (ID: {record_id})."
            )

    return add_fingerprint(name, template, db_path)


def verify_fingerprint(
    image_path: str | Path,
    fingerprint_id: int,
    threshold: float = DECISION_THRESHOLD,
    db_path: str | Path = DATABASE_PATH
) -> tuple[bool, float]:
    """Verify an input fingerprint against an enrolled identity."""

    initialize_database(db_path)

    record = get_fingerprint(fingerprint_id, db_path)

    if record is None:
        raise ValueError(f"Fingerprint ID {fingerprint_id} not found.")

    _, _, reference_template = record

    image = load_fingerprint(str(image_path))
    input_template = generate_template(image)

    return verify_templates(
        input_template,
        reference_template,
        threshold
    )


def identify_fingerprint(
    image_path: str | Path,
    threshold: float = DECISION_THRESHOLD,
    db_path: str | Path = DATABASE_PATH
) -> tuple[int | None, str | None, float]:
    """Identify a fingerprint against all enrolled templates."""

    initialize_database(db_path)

    records = get_all_fingerprints(db_path)

    if not records:
        return None, None, 0.0

    image = load_fingerprint(str(image_path))
    input_template = generate_template(image)

    # Map database IDs to the templates expected by the matching module.
    reference_templates = {
        str(record_id): template
        for record_id, _, template in records
    }

    identity, score = identify_template(
        input_template,
        reference_templates,
        threshold
    )

    if identity is None:
        return None, None, score

    # Retrieve the name associated with the identified database ID.
    names = {
        str(record_id): name
        for record_id, name, _ in records
    }

    return int(identity), names[identity], score

def list_enrollments(
    db_path: str | Path = DATABASE_PATH
) -> list[tuple[int, str]]:
    """List enrolled fingerprint IDs and names."""

    initialize_database(db_path)

    records = get_all_fingerprints(db_path)

    return [
        (record_id, name)
        for record_id, name, _ in records
    ]

def delete_enrollment(
    fingerprint_id: int,
    db_path: str | Path = DATABASE_PATH
) -> bool:
    """Delete an enrolled fingerprint by its database ID."""

    initialize_database(db_path)

    return delete_stored_fingerprint(fingerprint_id, db_path)

