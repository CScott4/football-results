"""Compatibility wrapper for the unified football predict command."""
import sys
from datetime import date

from football.cli import main


if __name__ == "__main__":
    if len(sys.argv) == 3 and not sys.argv[1].startswith("-"):
        arguments = [
            "predict",
            "--home-team", sys.argv[1],
            "--away-team", sys.argv[2],
            "--date", date.today().isoformat(),
        ]
    else:
        arguments = ["predict", *sys.argv[1:]]
    main(arguments)
