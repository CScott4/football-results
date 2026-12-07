"""Compatibility wrapper for the unified football backtest command."""
import sys

from football.cli import main


if __name__ == "__main__":
    main(["backtest", *sys.argv[1:]])
