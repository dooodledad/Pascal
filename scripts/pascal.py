"""The installed `pascal` command."""

from __future__ import annotations

import os
import sys

from engine.config import _install_dotenv_path, load_dotenv
from scripts import review

_USAGE = """\
Usage:
  pascal review https://github.com/OWNER/REPO/pull/NUMBER   review a public PR
  pascal review                                             review local changes
  pascal review --base main                                 review this branch

Reviews print here; nothing is posted to GitHub.
Run `pascal review --help` for every option."""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(_USAGE, file=sys.stderr)
        return 2
    if argv[0] in ("-h", "--help"):
        print(_USAGE)
        return 0
    if argv[0] != "review":
        print(f"Unknown command: {argv[0]}\n\n{_USAGE}", file=sys.stderr)
        return 2
    # The engine's default cache is ./data/cache. An installed command runs
    # in arbitrary folders and must not leave files there.
    load_dotenv(_install_dotenv_path())
    if not os.environ.get("REVIEW_CACHE_DIR", "").strip():
        os.environ["REVIEW_CACHE_DIR"] = "~/.cache/pascal"
    return review.main(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
