"""Create SQLite business tables from a validated domain model."""

import sqlite3
from collections.abc import Collection, Iterator, Sequence
from contextlib import ExitStack, closing

from pydantic import JsonValue

from ..models import (
    DomainField,
    DomainModel,
    EnumField,
    JsonObject,
    ReferenceField,
    valid_seed_value,
)

type DomainRows = dict[str, list[JsonObject]]

_SQL_TYPES = {
    "string": "TEXT",
    "integer": "INTEGER",
    "number": "REAL",
    "boolean": "INTEGER",
}


def _column_sql(name: str, field: DomainField) -> str:
    column = f'"{name}"'
    required = " NOT NULL" if field.required else ""
    if isinstance(field, ReferenceField):
        return f'{column} TEXT{required} REFERENCES "{field.target}" ("id")'
    if isinstance(field, EnumField):
        # DDL cannot bind parameters. Hex literals preserve quotes and NULs in enum values.
        values = ", ".join(
            f"CAST(X'{value.encode('utf-8').hex()}' AS TEXT)" for value in field.values
        )
        return f"{column} TEXT{required} CHECK ({column} IN ({values}))"
    sql_type = _SQL_TYPES[field.type]
    check = f" CHECK ({column} IN (0, 1))" if field.type == "boolean" else ""
    return f"{column} {sql_type}{required}{check}"


def create_domain_store(
    domain: DomainModel, rows: DomainRows | None = None
) -> sqlite3.Connection:
    """Create a fresh in-memory database and optionally load its initial records."""
    statements = ["PRAGMA foreign_keys = ON", "BEGIN"]
    for name, entity in domain.entities.items():
        columns = ['"id" TEXT PRIMARY KEY NOT NULL']
        columns.extend(
            _column_sql(name, field) for name, field in entity.fields.items()
        )
        statements.append(f'CREATE TABLE "{name}" ({", ".join(columns)}) STRICT')
        for field_name, field in entity.fields.items():
            if isinstance(field, ReferenceField):
                # The dot keeps generated index names outside the entity name namespace.
                statements.append(
                    f'CREATE INDEX "{name}.{field_name}" ON "{name}" ("{field_name}")'
                )
    statements.append("COMMIT")

    with ExitStack() as ownership:
        connection = ownership.enter_context(closing(sqlite3.connect(":memory:")))
        connection.executescript(";\n".join(statements) + ";")
        if rows:
            _insert_rows(connection, domain, rows)
        ownership.pop_all()
    return connection


def _insert_rows(db: sqlite3.Connection, domain: DomainModel, rows: DomainRows) -> None:
    with db:
        db.execute("BEGIN")
        # References can point to rows in tables loaded later in the same transaction.
        db.execute("PRAGMA defer_foreign_keys = ON")
        for name, records in rows.items():
            entity = domain.entities.get(name)
            if entity is None:
                raise ValueError(f"Seed rows refer to unknown entity {name!r}")
            fields = ["id", *entity.fields]
            columns = ", ".join(f'"{field}"' for field in fields)
            placeholders = ", ".join("?" for _ in fields)
            db.executemany(
                f'INSERT INTO "{name}" ({columns}) VALUES ({placeholders})',
                _row_values(name, entity.fields, records),
            )


def _row_values(
    entity: str, fields: dict[str, DomainField], records: list[JsonObject]
) -> Iterator[tuple[JsonValue, ...]]:
    for index, record in enumerate(records, start=1):
        if not isinstance(record.get("id"), str) or not record["id"].strip():
            raise ValueError(
                f"Seed row {entity}[{index}] requires a nonblank string id"
            )
        unknown = record.keys() - fields.keys() - {"id"}
        if unknown:
            raise ValueError(
                f"Seed row {entity}[{index}] contains unknown fields {sorted(unknown)}"
            )
        for field, spec in fields.items():
            if not valid_seed_value(spec, record.get(field)):
                raise ValueError(
                    f"Invalid {spec.type} in {entity}[{record['id']!r}].{field}"
                )
        yield (record["id"], *(record.get(field) for field in fields))


def record_from_row(
    names: Sequence[str], values: Sequence[JsonValue], boolean_fields: Collection[str]
) -> JsonObject:
    return {
        name: bool(value) if name in boolean_fields and value is not None else value
        for name, value in zip(names, values, strict=True)
    }


def read_domain_rows(db: sqlite3.Connection, domain: DomainModel) -> DomainRows:
    """Read all business records for trusted state inspection."""
    result: DomainRows = {}
    for name, entity in domain.entities.items():
        fields = ["id", *entity.fields]
        booleans = {
            field for field, spec in entity.fields.items() if spec.type == "boolean"
        }
        columns = ", ".join(f'"{field}"' for field in fields)
        rows = db.execute(f'SELECT {columns} FROM "{name}" ORDER BY "id"')
        result[name] = [record_from_row(fields, row, booleans) for row in rows]
    return result
