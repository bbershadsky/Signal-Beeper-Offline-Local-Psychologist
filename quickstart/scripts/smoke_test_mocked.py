#!/usr/bin/env python3
"""Run mocked smoke test to validate all major pipeline components."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlcipher_backend import open_backend  # noqa: E402


def python_exe() -> str:
    # Prefer the interpreter running this script so the smoke test always uses
    # the same Python (and thus the same site-packages) the parent picked.
    if sys.executable:
        return sys.executable
    for cand in ("python3", "python"):
        found = shutil.which(cand)
        if found:
            return found
    return "python"


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, msg: str) -> None:
    print(f"[{ts()}][smoke][{level}] {msg}")


def run(cmd: list[str], stage: str) -> tuple[int, str, str]:
    log("DEBUG", f"{stage}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


MOCK_MESSAGES = [
    ("c1", 1700000000000, "incoming", "hey this is a test from test@example.com"),
    ("c1", 1700000005000, "outgoing", "Sounds good, call me at +15551234567"),
    ("c2", 1700000010000, "incoming", "check https://example.com and ping @alice"),
    ("c2", 1700000015000, "outgoing", "I can help with that tomorrow morning"),
]


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def make_mock_db(db_path: Path, key_hex: str) -> None:
    backend = open_backend(db_path, key_hex=key_hex, compat=4)
    try:
        statements: list[str] = [
            "CREATE TABLE messages ("
            " id INTEGER PRIMARY KEY,"
            " conversationId TEXT,"
            " type TEXT,"
            " body TEXT,"
            " sent_at INTEGER,"
            " json TEXT"
            ");"
        ]
        for convo, sent_at, mtype, body in MOCK_MESSAGES:
            blob = json.dumps(
                {
                    "conversationId": convo,
                    "type": mtype,
                    "body": body,
                    "sent_at": sent_at,
                }
            )
            statements.append(
                "INSERT INTO messages (conversationId, type, body, sent_at, json) VALUES "
                f"({_sql_quote(convo)}, {_sql_quote(mtype)}, {_sql_quote(body)}, "
                f"{sent_at}, {_sql_quote(blob)});"
            )
        backend.executescript("\n".join(statements))
    finally:
        backend.close()


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return len([ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scripts-dir", required=True)
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    scripts_dir = Path(args.scripts_dir)
    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {"generated_at_utc": ts(), "checks": []}

    with tempfile.TemporaryDirectory(prefix="quickstart-smoke-") as td:
        tdir = Path(td)
        db_path = tdir / "db.sqlite"
        config_path = tdir / "config.json"
        key_hex = "11223344556677889900aabbccddeeff"
        config_path.write_text(json.dumps({"key": key_hex}) + "\n", encoding="utf-8")
        make_mock_db(db_path, key_hex)

        raw_path = out_dir / "smoke_raw_messages.jsonl"
        convo_path = out_dir / "smoke_conversations.jsonl"
        train_path = out_dir / "smoke_train.jsonl"
        val_path = out_dir / "smoke_val.jsonl"
        redaction_report = logs_dir / "smoke_redaction_report.json"

        py = python_exe()
        commands = [
            (
                "extract",
                [
                    py,
                    str(scripts_dir / "extract_signal.py"),
                    "--db",
                    str(db_path),
                    "--config",
                    str(config_path),
                    "--out",
                    str(raw_path),
                    "--debug",
                ],
            ),
            (
                "redact",
                [
                    py,
                    str(scripts_dir / "parse_and_redact.py"),
                    "--raw-jsonl",
                    str(raw_path),
                    "--out-conversations",
                    str(convo_path),
                    "--redaction-report",
                    str(redaction_report),
                ],
            ),
            (
                "prepare",
                [
                    py,
                    str(scripts_dir / "prepare_training.py"),
                    "--conversations",
                    str(convo_path),
                    "--train-out",
                    str(train_path),
                    "--val-out",
                    str(val_path),
                    "--min-words",
                    "1",
                ],
            ),
        ]

        overall_ok = True
        for name, cmd in commands:
            rc, stdout, stderr = run(cmd, stage=f"smoke-{name}")
            check = {"stage": name, "rc": rc, "stdout": stdout, "stderr": stderr}
            report["checks"].append(check)
            if rc != 0:
                overall_ok = False
                log("ERROR", f"{name} failed rc={rc}")
                if stdout:
                    log("ERROR", f"{name} stdout: {stdout}")
                if stderr:
                    log("ERROR", f"{name} stderr: {stderr}")
                break

        artifact_counts = {
            "raw_rows": count_lines(raw_path),
            "conversations": count_lines(convo_path),
            "train_samples": count_lines(train_path),
            "val_samples": count_lines(val_path),
        }
        report["artifact_counts"] = artifact_counts
        report["ok"] = bool(overall_ok and artifact_counts["raw_rows"] > 0 and artifact_counts["train_samples"] > 0)

    report_path = logs_dir / "smoke_test_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if not report["ok"]:
        log("ERROR", f"smoke test failed; see {report_path}")
        return 2

    log("INFO", f"smoke test passed; report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
