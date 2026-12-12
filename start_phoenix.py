"""Launch Arize Phoenix locally with .env configuration loaded."""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=env_path, override=False)

    from phoenix.server.main import main as phoenix_main

    sys.argv = ["phoenix", "serve", *sys.argv[1:]]
    phoenix_main()


if __name__ == "__main__":
    main()
