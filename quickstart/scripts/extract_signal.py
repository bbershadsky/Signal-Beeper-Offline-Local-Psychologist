#!/usr/bin/env python3
"""Extract message JSON from Signal SQLCipher DB."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sqlcipher_backend import (  # noqa: E402
    SqlCipherBackend,
    SqlCipherError,
    cli_backend_available,
    open_backend,
    python_backend_available,
)


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, msg: str) -> None:
    print(f"[{ts()}][extract][{level}] {msg}")


HEX_RE = re.compile(r"^[0-9a-fA-F]+$")


def file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return -1


def validate_hex_key(key: str, source: str) -> str:
    normalized = key.strip()
    if normalized.startswith("x'") and normalized.endswith("'"):
        normalized = normalized[2:-1]
    if not normalized:
        raise ValueError(f"{source} did not contain a usable key")
    if not HEX_RE.fullmatch(normalized):
        raise ValueError(f"{source} key is not valid hex")
    if len(normalized) < 16:
        raise ValueError(f"{source} key is too short to be a SQLCipher key")
    return normalized


def load_hex_key_from_key_file(key_file: Path, debug: bool = False) -> str:
    raw = key_file.read_text(encoding="utf-8").strip()
    if debug:
        log("DEBUG", f"loading key from key_file={key_file} size={file_size(key_file)} bytes")
    return validate_hex_key(raw, f"key file {key_file}")


def load_hex_key_from_config(config_json: Path, debug: bool = False) -> str:
    raw = config_json.read_text(encoding="utf-8")
    cfg = json.loads(raw)
    if debug:
        log("DEBUG", f"loading key from config={config_json} size={len(raw.encode('utf-8'))} bytes")
        log("DEBUG", f"config keys={sorted(cfg.keys())}")

    key = cfg.get("key")
    if key and isinstance(key, str):
        return validate_hex_key(key, f"config {config_json}")

    encrypted_key = cfg.get("encryptedKey")
    if encrypted_key:
        raise ValueError(
            "config.json contains 'encryptedKey' instead of plaintext 'key'. "
            "This airgapped extractor cannot decrypt Electron safeStorage blobs. "
            "Provide ./input/signal/key.txt with the plaintext SQLCipher hex key."
        )

    raise ValueError(
        "config.json missing supported key fields. Expected plaintext 'key', "
        "or provide ./input/signal/key.txt."
    )


def resolve_key(key_file: Path | None, config_json: Path | None, debug: bool = False) -> tuple[str, str]:
    if key_file is not None and key_file.exists():
        return load_hex_key_from_key_file(key_file, debug=debug), f"key_file:{key_file}"
    if config_json is not None and config_json.exists():
        return load_hex_key_from_config(config_json, debug=debug), f"config:{config_json}"
    raise FileNotFoundError("no key source found; provide --key-file or --config")


# Indexed columns we want to merge into each output row when present in the
# messages table. Newer Signal Desktop schemas strip many of these from the
# `json` blob and only keep them as dedicated SQL columns, so we have to pull
# them explicitly or downstream stages see no body / no conversationId.
PREFERRED_COLUMNS = [
    "id",
    "conversationId",
    "type",
    "body",
    "sent_at",
    "received_at",
    "received_at_ms",
    "source",
    "sourceServiceId",
    "sourceUuid",
    "sourceDevice",
    "hasAttachments",
    "readStatus",
    "seenStatus",
    "serverTimestamp",
    "serverGuid",
    "expirationStartTimestamp",
    "expireTimer",
    "isErased",
    "isViewOnce",
    "schemaVersion",
    "storyId",
    "timestamp",
]


OPEN_ATTEMPTS = [
    ("hex-compat4", True, 4),
    ("hex-compat3", True, 3),
    ("hex-default", True, None),
    ("no-key-probe", False, None),
]


def try_open_backend(
    db: Path, key: str, prefer: Optional[str], debug: bool = False
) -> tuple[SqlCipherBackend, str]:
    """Find a backend + pragma combo that can read the DB.

    Returns the open backend and a strategy label describing how it was opened.
    """
    failures: list[str] = []
    for label, with_key, compat in OPEN_ATTEMPTS:
        backend: Optional[SqlCipherBackend] = None
        try:
            backend = open_backend(
                db,
                key_hex=key if with_key else None,
                compat=compat,
                prefer=prefer,
            )
            backend.execute("SELECT count(*) FROM messages;")
            if debug:
                log("DEBUG", f"attempt={label} backend={backend.name} ok")
            return backend, f"{label}/{backend.name}"
        except Exception as exc:
            if backend is not None:
                backend.close()
            failures.append(f"{label}: {exc}")
            if debug:
                log("DEBUG", f"attempt={label} failed: {exc}")

    raise RuntimeError(
        "all SQLCipher open attempts failed. This usually means the key is "
        "wrong, the DB was copied from a different Signal profile, or the DB "
        "uses parameters not covered by the current retry set. details="
        + " | ".join(failures)
    )


def list_message_columns(backend: SqlCipherBackend, debug: bool = False) -> list[str]:
    rows = backend.execute("PRAGMA table_info(messages);")
    cols: list[str] = []
    for row in rows:
        # row layout: (cid, name, type, notnull, dflt_value, pk)
        if len(row) >= 2 and row[1]:
            cols.append(str(row[1]))
    if debug:
        log("DEBUG", f"messages columns ({len(cols)}): {cols}")
    return cols


def build_dump_query(columns: list[str]) -> str:
    available = [c for c in PREFERRED_COLUMNS if c in columns]

    # Merge order: start from the json blob (auxiliary fields) and overlay
    # each indexed column so authoritative SQL values win. We patch one column
    # at a time and skip NULLs, otherwise json_patch's RFC 7396 semantics would
    # treat a NULL indexed column as "delete this key" and silently drop the
    # value the json blob still has on older Signal schemas.
    expr = "COALESCE(json, '{}')" if "json" in columns else "'{}'"
    for c in available:
        patch = f"iif(\"{c}\" IS NOT NULL, json_object('{c}', \"{c}\"), '{{}}')"
        expr = f"json_patch({expr}, {patch})"

    order_keys = [c for c in ("sent_at", "received_at", "timestamp") if c in columns]
    order_clause = ""
    if order_keys:
        order_clause = " ORDER BY " + ", ".join(
            f"COALESCE(\"{c}\", 0)" for c in order_keys
        ) + " ASC"

    return f"SELECT {expr} FROM messages{order_clause};"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True)
    parser.add_argument("--config")
    parser.add_argument("--key-file")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--backend",
        choices=("auto", "python", "cli"),
        default="auto",
        help="Force a specific SQLCipher backend (default: auto).",
    )
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    db = Path(args.db)
    config = Path(args.config) if args.config else None
    key_file = Path(args.key_file) if args.key_file else None
    out = Path(args.out)

    if not db.exists():
        raise FileNotFoundError(f"db not found: {db}")
    if config is not None and not config.exists():
        raise FileNotFoundError(f"config not found: {config}")
    if key_file is not None and not key_file.exists():
        raise FileNotFoundError(f"key file not found: {key_file}")

    if args.debug:
        log("DEBUG", f"db={db} size={file_size(db)} bytes")
        log("DEBUG", f"config={config} exists={bool(config and config.exists())}")
        log("DEBUG", f"key_file={key_file} exists={bool(key_file and key_file.exists())}")
        log(
            "DEBUG",
            f"backend availability: python={python_backend_available()} "
            f"cli={cli_backend_available()} requested={args.backend}",
        )

    key, source = resolve_key(key_file, config, debug=args.debug)
    if args.debug:
        log("DEBUG", f"using key source={source} key_len={len(key)} hex_chars")

    prefer = None if args.backend == "auto" else args.backend
    try:
        backend, strategy = try_open_backend(db, key, prefer=prefer, debug=args.debug)
    except (RuntimeError, SqlCipherError) as exc:
        log("ERROR", str(exc))
        return 2

    try:
        columns = list_message_columns(backend, debug=args.debug)
    except SqlCipherError as exc:
        log("ERROR", str(exc))
        return 3
    finally:
        pass

    available = [c for c in PREFERRED_COLUMNS if c in columns]
    if not available and "json" not in columns:
        log("ERROR", f"messages table has no recognized columns; got {columns}")
        backend.close()
        return 4
    log(
        "INFO",
        f"using strategy={strategy} indexed_cols={available} "
        f"json_col_present={'json' in columns}",
    )

    dump_sql = build_dump_query(columns)
    if args.debug:
        log("DEBUG", f"dump query: {dump_sql}")

    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with out.open("w", encoding="utf-8") as f:
            for row in backend.iter_rows(dump_sql):
                if not row:
                    continue
                value = row[0]
                if value is None:
                    continue
                f.write(str(value) + "\n")
                written += 1
    except SqlCipherError as exc:
        log("ERROR", f"dump query failed: {exc}")
        backend.close()
        return 5

    backend.close()
    if args.debug:
        log("DEBUG", f"selected_strategy={strategy} row_count={written}")
    log("INFO", f"wrote {written} raw message rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
