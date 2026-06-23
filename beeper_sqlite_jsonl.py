"""Compatibility wrapper for the durable local Beeper SQLite exporter."""

from beeper_to_jsonl import main


if __name__ == "__main__":
    raise SystemExit(main())