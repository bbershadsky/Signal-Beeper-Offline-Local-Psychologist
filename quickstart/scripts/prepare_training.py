#!/usr/bin/env python3
"""Convert parsed conversations into ChatML train/val JSONL."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, msg: str) -> None:
    print(f"[{ts()}][prepare][{level}] {msg}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--train-out", required=True)
    parser.add_argument("--val-out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-window", type=int, default=6)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    conv_path = Path(args.conversations)
    train_out = Path(args.train_out)
    val_out = Path(args.val_out)

    if not conv_path.exists():
        raise FileNotFoundError(f"missing conversations file: {conv_path}")

    by_contact: dict[str, list[dict]] = defaultdict(list)

    for line in conv_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        convo = json.loads(line)
        contact = convo["contact"]
        msgs = convo["messages"]
        for i, msg in enumerate(msgs):
            if msg["role"] != "assistant":
                continue
            if len(msg["content"].strip().split()) < args.min_words:
                continue
            context = msgs[max(0, i - args.context_window):i]
            if not context:
                continue
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are the best-self communication assistant for [USER]. "
                        "Preserve their voice, humor, and cadence while favoring clarity, "
                        "empathy, accountability, and constructive tone."
                    ),
                }
            ]
            for c in context:
                messages.append({"role": c["role"], "content": c["content"]})
            messages.append({"role": "assistant", "content": msg["content"]})
            by_contact[contact].append({"messages": messages})

    contacts = list(by_contact.keys())
    random.shuffle(contacts)
    split = int(len(contacts) * 0.95)
    train_contacts = set(contacts[:split])

    train_samples: list[dict] = []
    val_samples: list[dict] = []
    for contact, samples in by_contact.items():
        if contact in train_contacts:
            train_samples.extend(samples)
        else:
            val_samples.extend(samples)

    random.shuffle(train_samples)
    random.shuffle(val_samples)

    train_out.parent.mkdir(parents=True, exist_ok=True)
    with train_out.open("w", encoding="utf-8") as f:
        for sample in train_samples:
            f.write(json.dumps(sample, ensure_ascii=True) + "\n")
    with val_out.open("w", encoding="utf-8") as f:
        for sample in val_samples:
            f.write(json.dumps(sample, ensure_ascii=True) + "\n")

    log("INFO", f"contacts={len(contacts)} train_samples={len(train_samples)} val_samples={len(val_samples)}")
    if args.debug:
        log("DEBUG", f"train_out={train_out} val_out={val_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
