"""Evaluate generated SELECT statements against an isolated projection of one attempt."""

import json
import math
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from functools import partial

from ..models import JsonObject
from ..runtime.session import WorldState
from ..scenarios import InfeasibleScenario

_DATE_FUNCTIONS = {"date", "time", "datetime", "julianday", "unixepoch", "strftime"}
QUERY_FUNCTIONS = (
    frozenset(
        """
abs avg cast ceil char coalesce concat count dense_rank floor glob group_concat hex iif ifnull
instr json json_array json_array_length json_each json_extract json_group_array
json_group_object json_object json_quote json_tree json_type json_valid json_remove
json_set json_insert json_replace json_patch -> ->>
lag lead length like lower ltrim max min nullif rank replace round row_number rtrim
substr substring sum total trim typeof upper
""".split()
    )
    | _DATE_FUNCTIONS
)
_TABLES = {"before_rows", "after_rows", "before_apps", "after_apps", "tool_calls"}
_JSON_TABLES = {"json_each", "json_tree"}


def _register_date_functions(
    db: sqlite3.Connection, calendar: sqlite3.Connection
) -> None:
    # SQLite's implicit 'now' and host timezone would change a published replay.
    def dated(name: str, *args):
        index = 1 if name == "strftime" else 0
        if len(args) <= index:
            raise ValueError("Date functions need an explicit timestamp or :clock")
        if any(
            isinstance(v, bytes) or isinstance(v, str) and "\x00" in v for v in args
        ):
            raise ValueError("Date functions require text or numeric values")
        parts = [
            v.casefold().strip() if isinstance(v, str) else v for v in args[index:]
        ]
        if parts[0] in {"now", "subsec", "subsecond"} or any(
            p in {"utc", "localtime"} for p in parts[1:]
        ):
            raise ValueError("Date functions need a fixed timestamp and timezone")
        placeholders = ",".join("?" for _ in args)
        row = calendar.execute(f"SELECT {name}({placeholders})", args).fetchone()
        return row[0]

    for name in _DATE_FUNCTIONS:
        db.create_function(name, -1, partial(dated, name), deterministic=True)


@contextmanager
def attempt_database(
    initial: WorldState, final: WorldState, trace: list[JsonObject]
) -> Iterator[sqlite3.Connection]:
    with (
        closing(sqlite3.connect(":memory:", cached_statements=0)) as db,
        closing(sqlite3.connect(":memory:")) as calendar,
    ):
        _register_date_functions(db, calendar)
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("PRAGMA trusted_schema=OFF")
        for phase, state in (("before", initial), ("after", final)):
            db.execute(
                f"CREATE TABLE {phase}_rows(entity TEXT, id TEXT, data TEXT, PRIMARY KEY(entity, id))"
            )
            db.executemany(
                f"INSERT INTO {phase}_rows VALUES (?,?,?)",
                (
                    (entity, row["id"], json.dumps(row, allow_nan=False))
                    for entity, rows in state["domain"].items()
                    for row in rows
                ),
            )
            db.execute(f"CREATE TABLE {phase}_apps(app TEXT PRIMARY KEY, data TEXT)")
            db.executemany(
                f"INSERT INTO {phase}_apps VALUES (?,?)",
                (
                    (app, json.dumps(data, allow_nan=False))
                    for app, data in state["provider"].items()
                ),
            )
        db.execute(
            "CREATE TABLE tool_calls(step INTEGER PRIMARY KEY, tool_id TEXT, arguments TEXT, result TEXT)"
        )
        db.executemany(
            "INSERT INTO tool_calls VALUES (?,?,?,?)",
            (
                (
                    i,
                    call["tool_id"],
                    json.dumps(call["arguments"]),
                    json.dumps(call["result"]),
                )
                for i, call in enumerate(trace)
            ),
        )
        # Initialize the two built-in JSON virtual tables before restricting access.
        for name in _JSON_TABLES:
            db.execute(f"SELECT value FROM {name}('[]')").fetchall()
        db.execute("PRAGMA query_only=ON")
        db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 32_768)
        db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8_388_608)
        db.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 100)
        db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 64)
        db.row_factory = sqlite3.Row
        yield db


def run_query(
    db: sqlite3.Connection,
    sql: str,
    *,
    answer: str,
    clock: datetime | None,
    evidence: bool = False,
) -> list[JsonObject]:
    tables = {"before_rows", "before_apps"} if evidence else _TABLES
    accessed = set()

    def authorize(op: int, first: str, second: str, database: str, trigger: str) -> int:
        if op == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if op == sqlite3.SQLITE_READ and first in tables | _JSON_TABLES:
            accessed.add(first)
            return sqlite3.SQLITE_OK
        if op == sqlite3.SQLITE_FUNCTION and second in QUERY_FUNCTIONS:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    steps = 0

    def limit_steps() -> int:
        nonlocal steps
        steps += 1
        return int(steps > 2000)

    bindings = {"clock": clock.isoformat() if clock else None}
    if not evidence:
        bindings["answer"] = answer
    db.set_authorizer(authorize)
    db.set_progress_handler(limit_steps, 1000)
    try:
        cursor = db.execute(sql, bindings)
        if cursor.description is None:
            raise InfeasibleScenario("A verifier query must return rows")
        columns = [col[0] for col in cursor.description]
        if len(columns) != len(set(columns)):
            raise InfeasibleScenario("Use distinct column names in verifier queries")
        # Iterate so an oversized evidence projection is rejected before buffering it all.
        rows = []
        size = 0
        for row in cursor:
            record = dict(row)
            if any(isinstance(v, bytes) for v in record.values()):
                raise InfeasibleScenario(
                    "Verifier queries must return JSON scalar values"
                )
            if any(
                isinstance(v, float) and not math.isfinite(v) for v in record.values()
            ):
                raise InfeasibleScenario("Verifier queries must return finite numbers")
            size += len(json.dumps(record, allow_nan=False))
            if size > 64_000 or len(rows) >= (200 if evidence else 1):
                raise InfeasibleScenario(
                    "Verifier query result exceeds the allowed size"
                )
            rows.append(record)
        if evidence and (not rows or not accessed & tables):
            raise InfeasibleScenario(
                "Rubric evidence must select facts from the starting state"
            )
        return rows
    except sqlite3.Error as error:
        raise InfeasibleScenario(f"Invalid verifier query: {error}") from error
    finally:
        db.set_progress_handler(None, 0)
        db.set_authorizer(None)
