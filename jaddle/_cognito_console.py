"""The ``jaddle-cognito`` command: open the COGNITO console in a browser window.

The console lives in the repository's ``jaddle-cognito/app/`` folder, not in the
package, so the command works from a source checkout (``pip install -e .``).
It starts the console's server with ``--open``, which opens the console in a
browser window in app mode (no tabs or address bar; see server.py). If the
console is already running on that port, it only opens the window.

    jaddle-cognito [--run-dir DIR] [--port 8765] [--host 127.0.0.1]

Ctrl+C stops the console; a Claude session or Jaddle run started from it keeps going.
"""

import os
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parent.parent / "jaddle-cognito" / "app" / "server.py"


def main() -> None:
    if not SERVER.is_file():
        sys.exit(
            "jaddle-cognito: the console is not installed with the package. Run it from "
            "a Jaddle source checkout installed with `pip install -e .` "
            f"(looked for {SERVER})."
        )
    os.execv(sys.executable, [sys.executable, "-u", str(SERVER), "--open", *sys.argv[1:]])


if __name__ == "__main__":
    main()
