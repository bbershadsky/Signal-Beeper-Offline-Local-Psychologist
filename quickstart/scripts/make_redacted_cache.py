#!/usr/bin/env python3
"""Build a cached, redacted conversation artifact for local Ollama chat."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, msg: str) -> None:
    print(f"[{ts()}][cache][{level}] {msg}")


WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in WORD_RE.findall(text)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--out-cache", required=True)
    args = parser.parse_args()

    conv_path = Path(args.conversations)
    out_cache = Path(args.out_cache)
    if not conv_path.exists():
        raise FileNotFoundError(f"missing conversations file: {conv_path}")

    entries: list[dict] = []
    conv_count = 0
    for line in conv_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        convo = json.loads(line)
        conv_count += 1
        contact = convo.get("contact", "[CONTACT_UNKNOWN]")
        for msg in convo.get("messages", []):
            text = msg.get("content", "").strip()
            if not text:
                continue
            entries.append(
                {
                    "contact": contact,
                    "role": msg.get("role", "user"),
                    "timestamp": int(msg.get("timestamp") or 0),
                    "content": text,
                    "tokens": tokenize(text)[:32],
                }
            )

    entries.sort(key=lambda e: e["timestamp"])
    cache = {
        "generated_at_utc": ts(),
        "source": str(conv_path),
        "conversation_count": conv_count,
        "message_count": len(entries),
        "entries": entries,
    }
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    out_cache.write_text(json.dumps(cache, ensure_ascii=True) + "\n", encoding="utf-8")
    log("INFO", f"wrote cache: {out_cache} messages={len(entries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
