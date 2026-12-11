"""Run one pinned env0 application in a process owned by an Agent World Studio session."""

import sys
from pathlib import Path

import uvicorn


def serve(app_id: str, root: Path) -> None:
    if app_id == "gmail":
        from mock_gmail.server import create_app
        from mock_gmail.state import snapshots
    elif app_id == "slack":
        from mock_slack.server import create_app
        from mock_slack.state import snapshots
    else:
        raise ValueError(f"Unsupported env0 app {app_id!r}")

    # The pinned release resolves snapshots relative to the installed package.
    snapshots.SNAPSHOTS_DIR = root
    app = create_app(db_path=str(root / "state.db"), enable_mcp=False)
    uvicorn.run(app, uds=str(root / "http.sock"), log_level="warning")


if __name__ == "__main__":
    serve(sys.argv[1], Path(sys.argv[2]))
