"""Fill the placeholders in the bounds prompt template and print the result.

Reads  prompt_template.md (the template), next to this script
Writes prompt.md  (the populated prompt), next to this script

Fields: {MODEL_PATH}, {TIME_BUDGET}, {CADENCE}, {LOG_DIR}.
Any field not given on the command line is left as its placeholder and reported.

Usage:
    python create_prompt.py --model-path /path/to/model.mps.gz \
        --time-budget "4 hours" --cadence 15 --log-dir /path/to/logs
"""

import argparse
import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "prompt_template.md"
OUTPUT = HERE / "prompt.md"

# Only the upper-case named fields are placeholders; JSON braces are left alone.
FIELD = re.compile(r"\{([A-Z][A-Z_]*)\}")

# Clipboard back ends, tried in order. The first one that exists and succeeds wins.
CLIPBOARD_COMMANDS = [
    ["wl-copy"],
    ["xclip", "-selection", "clipboard"],
    ["xsel", "--clipboard", "--input"],
]


def copy_to_clipboard(text: str) -> str:
    """Copy text to the system clipboard. Returns the method used, or raises RuntimeError."""
    for cmd in CLIPBOARD_COMMANDS:
        if shutil.which(cmd[0]):
            result = subprocess.run(cmd, input=text.encode("utf-8"), check=False)
            if result.returncode == 0:
                return cmd[0]
    # Fallback: OSC 52 asks the terminal emulator to set the clipboard.
    # Works in terminals that allow it (e.g. kitty, WezTerm, iTerm2, recent VTE, VS Code).
    if sys.stdout.isatty():
        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        sys.stdout.write(f"\033]52;c;{payload}\a")
        sys.stdout.flush()
        return "OSC 52 (terminal)"
    raise RuntimeError("no clipboard tool found (install wl-clipboard or xclip)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", help="value for {MODEL_PATH}")
    parser.add_argument("--time-budget", help="value for {TIME_BUDGET}, e.g. '4 hours'")
    parser.add_argument("--cadence", help="value for {CADENCE}, in minutes")
    parser.add_argument("--log-dir", help="value for {LOG_DIR}")
    args = parser.parse_args()

    values = {
        "MODEL_PATH": args.model_path,
        "TIME_BUDGET": args.time_budget,
        "CADENCE": args.cadence,
        "LOG_DIR": args.log_dir,
    }

    template = TEMPLATE.read_text(encoding="utf-8")
    missing = set()

    def substitute(match: re.Match) -> str:
        name = match.group(1)
        value = values.get(name)
        if value is None:
            missing.add(name)
            return match.group(0)
        return str(value)

    filled = FIELD.sub(substitute, template)
    OUTPUT.write_text(filled, encoding="utf-8")

    try:
        method = copy_to_clipboard(filled)
    except RuntimeError as exc:
        print(f"[create_prompt] {exc}", file=sys.stderr)
        return 1

    print(f"[create_prompt] copied to clipboard via {method}; saved to {OUTPUT}")
    if missing:
        print(
            f"[create_prompt] unfilled fields left as placeholders: {', '.join(sorted(missing))}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
