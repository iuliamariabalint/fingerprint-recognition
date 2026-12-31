import sqlite3
from pathlib import Path
import json
from dataclasses import asdict
from contextlib import closing

from algorithm.minutiae import Minutia

DATABASE_PATH = Path(__file__).resolve().parent.parent / "data" / "fingerprints.db"

def initialize_database(db_path: str | Path = DATABASE_PATH) -> None:
    """Create the fingerprint database and table if they do not exist."""

    db_path = Path(db_path)

    # Create the database directory if necessary.
    db_path.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS fingerprints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    template TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)


def serialize_template(template: list[Minutia]) -> str:
    """Serialize a minutiae template into JSON."""

    return json.dumps([asdict(minutia) for minutia in template])

def deserialize_template(data: str) -> list[Minutia]:
    """Deserialize a JSON string into a minutiae template."""

    return [
        Minutia(**minutia)
        for minutia in json.loads(data)
    ]

def add_fingerprint(
    name: str,
    template: list[Minutia],
    db_path: str | Path = DATABASE_PATH
) -> int:
    """Store a fingerprint template and return its database ID."""

    if not name.strip():
        raise ValueError("Name cannot be empty.")

    if not template:
        raise ValueError("Fingerprint template cannot be empty.")

    serialized_template = serialize_template(template)

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO fingerprints (name, template)
                VALUES (?, ?)
                """,
                (name.strip(), serialized_template)
            )

            return cursor.lastrowid
        
def get_fingerprint(
    fingerprint_id: int,
    db_path: str | Path = DATABASE_PATH
) -> tuple[int, str, list[Minutia]] | None:
    """Retrieve a fingerprint record by ID."""

    with closing(sqlite3.connect(db_path)) as connection:
        cursor = connection.execute(
            """
            SELECT id, name, template
            FROM fingerprints
            WHERE id = ?
            """,
            (fingerprint_id,)
        )

        record = cursor.fetchone()

    if record is None:
        return None

    record_id, name, serialized_template = record

    return (
        record_id,
        name,
        deserialize_template(serialized_template)
    )

def get_all_fingerprints(
    db_path: str | Path = DATABASE_PATH
) -> list[tuple[int, str, list[Minutia]]]:
    """Retrieve all enrolled fingerprints."""

    with closing(sqlite3.connect(db_path)) as connection:
        cursor = connection.execute(
            """
            SELECT id, name, template
            FROM fingerprints
            ORDER BY id
            """
        )

        records = cursor.fetchall()

    return [
        (record_id, name, deserialize_template(template))
        for record_id, name, template in records
    ]


def delete_fingerprint(
    fingerprint_id: int,
    db_path: str | Path = DATABASE_PATH
) -> bool:
    """Delete a fingerprint by ID and return whether it was found."""

    with closing(sqlite3.connect(db_path)) as connection:
        with connection:
            cursor = connection.execute(
                """
                DELETE FROM fingerprints
                WHERE id = ?
                """,
                (fingerprint_id,)
            )

            return cursor.rowcount > 0

