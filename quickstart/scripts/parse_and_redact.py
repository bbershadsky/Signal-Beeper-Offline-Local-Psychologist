#!/usr/bin/env python3
"""Parse raw Signal JSON lines and redact PII."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


PATTERNS = {
    "phone": re.compile(r"\+?\d{10,15}"),
    "email": re.compile(r"\b\S+@\S+\.\S+\b"),
    "url": re.compile(r"https?://\S+|www\.\S+"),
    "handle": re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}"),
    "address": re.compile(
        r"\b\d{1,6}\s+[A-Za-z0-9.\- ]+\s(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Lane|Ln|Dr|Drive)\b",
        flags=re.IGNORECASE,
    ),
    "api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    "mapbox_token": re.compile(r"\b(?:pk|sk)\.eyJ[0-9A-Za-z_-]{20,}\b"),
    "crypto_address": re.compile(r"\b(?:bc1[a-z0-9]{20,}|0x[a-fA-F0-9]{40})\b"),
    "env_secret": re.compile(
        r"(?i)\b(?:api[_-]?key|secret|token|password|access[_-]?token)\s*=\s*\S+"
    ),
}

TOKENS = {
    "phone": "[PHONE]",
    "email": "[EMAIL]",
    "url": "[URL]",
    "handle": "[HANDLE]",
    "address": "[ADDRESS]",
    "api_key": "[API_KEY]",
    "mapbox_token": "[TOKEN]",
    "crypto_address": "[CRYPTO_ADDRESS]",
    "env_secret": "[SECRET]",
}


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, msg: str) -> None:
    print(f"[{ts()}][redact][{level}] {msg}")


def stable_contact_token(value: str) -> str:
    return f"[CONTACT_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:8]}]"


def redact_text(text: str, counters: dict[str, int]) -> str:
    out = text
    for key, pattern in PATTERNS.items():
        found = pattern.findall(out)
        if found:
            counters[key] += len(found)
            out = pattern.sub(TOKENS[key], out)
    return out


def is_my_message(msg: dict) -> bool:
    if msg.get("role") in {"assistant", "user"}:
        return msg.get("role") == "assistant"
    if isinstance(msg.get("is_sent_by_me"), bool):
        return bool(msg.get("is_sent_by_me"))
    return msg.get("type") == "outgoing"


def extract_text(msg: dict) -> str:
    for key in ("body", "content", "text"):
        value = msg.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    message_payload = msg.get("message")
    if isinstance(message_payload, str) and message_payload.strip():
        return message_payload.strip()
    if isinstance(message_payload, dict):
        value = message_payload.get("text")
        if isinstance(value, str) and value.strip():
            return value.strip()

    edit_history = msg.get("editHistory")
    if isinstance(edit_history, list):
        for item in reversed(edit_history):
            if not isinstance(item, dict):
                continue
            for key in ("body", "message", "content", "text"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

    data_message = msg.get("dataMessage")
    if isinstance(data_message, dict):
        for key in ("body", "message", "content", "text"):
            value = data_message.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-jsonl", required=True)
    parser.add_argument("--out-conversations", required=True)
    parser.add_argument("--redaction-report", required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    raw_jsonl = Path(args.raw_jsonl)
    out_conversations = Path(args.out_conversations)
    redaction_report = Path(args.redaction_report)

    if not raw_jsonl.exists():
        raise FileNotFoundError(f"missing input: {raw_jsonl}")

    redaction_counts = defaultdict(int)
    convos: dict[str, list[dict]] = defaultdict(list)
    parse_errors = 0
    ok_markers = 0
    no_text_rows = 0
    kept_messages = 0
    sample_no_text_keys: list[str] = []

    for idx, line in enumerate(raw_jsonl.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        if line == "ok":
            ok_markers += 1
            if args.debug:
                log("DEBUG", f"line {idx} sqlcipher ok marker skipped")
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            parse_errors += 1
            if args.debug:
                log("DEBUG", f"line {idx} invalid json")
            continue

        body = extract_text(msg)
        if len(body) < 2:
            no_text_rows += 1
            if args.debug and len(sample_no_text_keys) < 5:
                sample_no_text_keys.append(",".join(sorted(msg.keys())))
                log("DEBUG", f"line {idx} no text payload keys={sorted(msg.keys())}")
            continue

        convo_id = str(
            msg.get("conversationId")
            or msg.get("sourceServiceId")
            or msg.get("chat_id")
            or msg.get("room_id")
            or "unknown"
        )
        contact = stable_contact_token(convo_id)
        content = redact_text(body, redaction_counts)
        timestamp = int(msg.get("sent_at") or msg.get("timestamp") or 0)
        convos[contact].append(
            {
                "role": "assistant" if is_my_message(msg) else "user",
                "content": content,
                "timestamp": timestamp,
                "contact": contact,
            }
        )
        kept_messages += 1

    out_conversations.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out_conversations.open("w", encoding="utf-8") as f:
        for contact, messages in sorted(convos.items(), key=lambda kv: kv[0]):
            messages.sort(key=lambda m: m["timestamp"])
            if len(messages) < 2:
                continue
            kept += 1
            f.write(
                json.dumps(
                    {"contact": contact, "count": len(messages), "messages": messages},
                    ensure_ascii=True,
                )
                + "\n"
            )

    report = {
        "generated_at_utc": ts(),
        "input_file": str(raw_jsonl),
        "output_file": str(out_conversations),
        "conversations_kept": kept,
        "messages_kept": kept_messages,
        "parse_errors": parse_errors,
        "sqlcipher_ok_markers_skipped": ok_markers,
        "rows_without_text_payload": no_text_rows,
        "sample_no_text_keys": sample_no_text_keys,
        "redactions": dict(redaction_counts),
    }
    redaction_report.parent.mkdir(parents=True, exist_ok=True)
    redaction_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log(
        "INFO",
        f"kept_conversations={kept} kept_messages={kept_messages} "
        f"parse_errors={parse_errors} no_text_rows={no_text_rows} ok_markers={ok_markers}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
