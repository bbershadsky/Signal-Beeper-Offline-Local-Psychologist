#!/usr/bin/env python3
"""Export anonymized conversations into chunked analysis files."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, msg: str) -> None:
    print(f"[{ts()}][analysis-export][{level}] {msg}")


def words(text: str) -> list[str]:
    return text.split()


def join_words(parts: list[str]) -> str:
    return " ".join(parts).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--chunks-jsonl", required=True)
    parser.add_argument("--combined-txt", required=True)
    parser.add_argument("--chunk-words", type=int, default=1200)
    parser.add_argument("--overlap-words", type=int, default=120)
    args = parser.parse_args()

    conv_path = Path(args.conversations)
    chunks_out = Path(args.chunks_jsonl)
    combined_out = Path(args.combined_txt)
    if not conv_path.exists():
        raise FileNotFoundError(f"missing conversations file: {conv_path}")
    if args.chunk_words < 100:
        raise ValueError("--chunk-words too small; use >=100")
    if args.overlap_words < 0 or args.overlap_words >= args.chunk_words:
        raise ValueError("--overlap-words must be >=0 and < chunk size")

    lines: list[str] = []
    conv_count = 0
    msg_count = 0
    # Track word-index ranges per contact in the combined token stream so each
    # chunk can record which conversations it actually contains.
    contact_ranges: list[tuple[str, int, int]] = []  # (contact, word_start, word_end)
    word_cursor = 0

    for raw in conv_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        convo = json.loads(raw)
        conv_count += 1
        contact = convo.get("contact", "[CONTACT_UNKNOWN]")
        contact_start = word_cursor

        header = f"=== conversation {contact} ==="
        lines.append(header)
        word_cursor += len(words(header))

        for m in convo.get("messages", []):
            role = m.get("role", "user")
            content = m.get("content", "").strip()
            if not content:
                continue
            msg_count += 1
            line = f"{role}: {content}"
            lines.append(line)
            word_cursor += len(words(line))

        lines.append("")
        contact_ranges.append((contact, contact_start, word_cursor))

    combined = "\n".join(lines).strip() + "\n"
    combined_out.parent.mkdir(parents=True, exist_ok=True)
    combined_out.write_text(combined, encoding="utf-8")

    tokens = words(combined)
    chunks: list[dict] = []
    step = args.chunk_words - args.overlap_words
    idx = 0
    chunk_id = 0
    while idx < len(tokens):
        chunk_tokens = tokens[idx:idx + args.chunk_words]
        if not chunk_tokens:
            break
        text = join_words(chunk_tokens)
        chunk_start = idx
        chunk_end = idx + len(chunk_tokens)
        contacts_in_chunk = [
            c for (c, cs, ce) in contact_ranges
            if cs < chunk_end and ce > chunk_start
        ]
        chunks.append(
            {
                "chunk_id": chunk_id,
                "word_start": chunk_start,
                "word_end": chunk_end,
                "word_count": len(chunk_tokens),
                "contacts": contacts_in_chunk,
                "content": text,
            }
        )
        chunk_id += 1
        idx += step

    with chunks_out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=True) + "\n")

    log(
        "INFO",
        f"conversations={conv_count} messages={msg_count} chunks={len(chunks)} "
        f"chunk_words={args.chunk_words} overlap={args.overlap_words}",
    )
    log("INFO", f"wrote {combined_out} and {chunks_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
