"""Run the optional WebKit flow on an isolated loopback application."""

import os
import secrets
import subprocess
import tempfile
from pathlib import Path
from threading import Thread

from werkzeug.serving import make_server

from app import create_app
from tracking import SnapshotStore


def main():
    password = secrets.token_urlsafe(32)
    os.environ["PLANNER_ADMIN_PASSWORD"] = password
    os.environ["PLANNER_ADMIN_SSO_ENABLED"] = "0"
    with tempfile.TemporaryDirectory() as directory:
        app = create_app(
            {
                "TRACKING_ENABLED": True,
                "SESSION_COOKIE_SECURE": False,
                "SNAPSHOT_STORE": SnapshotStore(Path(directory) / "snapshots.sqlite3"),
                "SECRET_KEY": secrets.token_urlsafe(32),
            }
        )
        with make_server("127.0.0.1", 0, app, threaded=True) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                subprocess.run(
                    ["node", str(Path(__file__).with_suffix(".cjs")), str(server.server_port)],
                    check=True,
                    timeout=120,
                )
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    main()
