"""Search and page saved workspace artifacts for the file and seed inspectors."""

import json
from collections.abc import Mapping

from .artifacts import Artifact, json_collections, read_json, read_jsonl_page

PAGE_SIZE = 50
PREVIEW_LIMIT = 8 * 1024 * 1024


def preview(artifact: Artifact, query: Mapping[str, str]) -> dict:
    path = artifact.path
    search = query.get("records", "")
    try:
        page = max(1, int(query.get("p", "1")))
    except ValueError:
        page = 1
    context = {"file": artifact, "record_search": search, "page_number": page}
    if artifact.size > PREVIEW_LIMIT and path.suffix != ".jsonl":
        return {
            **context,
            "notice": "This file exceeds the 8 MiB preview limit. Download it to inspect the full contents.",
        }
    try:
        if path.suffix == ".jsonl":
            rows, total = read_jsonl_page(
                path, query=search, page=page - 1, page_size=PAGE_SIZE
            )
        elif path.suffix == ".json":
            value = read_json(path)
            context["raw_text"] = json.dumps(value, indent=2, ensure_ascii=False)
            collections = json_collections(value)
            if not collections:
                return context
            collection = query.get("collection", next(iter(collections)))
            if collection not in collections:
                return {**context, "notice": "The selected collection is unavailable."}
            context.update(collections=list(collections), collection=collection)
            matches = [
                row
                for row in collections[collection]
                if not search
                or search.casefold() in json.dumps(row, ensure_ascii=False).casefold()
            ]
            total = len(matches)
            rows = matches[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
        else:
            return {**context, "raw_text": path.read_text(encoding="utf-8")}
    except UnicodeDecodeError:
        return {
            **context,
            "notice": "Binary artifact. Download it to inspect the original.",
        }
    except ValueError as error:
        if artifact.size <= PREVIEW_LIMIT:
            context["raw_text"] = path.read_text(encoding="utf-8", errors="replace")
        return {**context, "notice": f"Cannot preview {path.name}. {error}"}
    except OSError as error:
        return {**context, "notice": f"Cannot preview {path.name}. {error}"}
    return {
        **context,
        "records": rows,
        "total": total,
        "pages": max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE),
    }
