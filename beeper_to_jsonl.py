import argparse
import json
import os
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_DB = (
    Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
    / "BeeperTexts"
    / "index.db"
)
DEFAULT_OUTPUT = Path("beeper_messages.jsonl")
DEFAULT_STATE = Path("beeper_state.json")
MESSAGE_TYPES = {"TEXT", "NOTICE", "EMOTE", "IMAGE", "VIDEO", "FILE", "AUDIO", "VOICE", "LOCATION", "STICKER"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(msg: str) -> None:
    print(f"[beeper] {msg}")


def load_json(path: Path, default: Any) -> Any:
    if not path.exists() or path.stat().st_size == 0:
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def parse_json_maybe(raw: Any) -> Any:
    if not raw:
        return None
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None


def compact_message_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    return {
        "text": payload.get("text"),
        "sort_key": payload.get("sortKey"),
        "sender_id": payload.get("senderID"),
        "thread_id": payload.get("threadID"),
        "is_deleted": payload.get("isDeleted"),
        "is_sender": payload.get("isSender"),
        "behavior": payload.get("behavior"),
        "attachments": payload.get("attachments") or [],
        "links": payload.get("links") or [],
        "mentions": payload.get("mentions") or [],
        "extra": payload.get("extra") or {},
    }


def open_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def snapshot_database(source: Path, snapshot: Path) -> None:
    """Use SQLite's backup API so we read a consistent local snapshot."""
    if snapshot.exists():
        snapshot.unlink()
    src = open_readonly(source)
    dst = sqlite3.connect(snapshot)
    try:
        src.backup(dst, pages=2000, sleep=0.05)
    finally:
        dst.close()
        src.close()


def table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "select 1 from sqlite_master where type='table' and name=?",
        (table,),
    ).fetchone()
    return row is not None


def load_threads(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    if not table_exists(conn, "threads"):
        return {}
    threads: dict[str, dict[str, Any]] = {}
    for row in conn.execute("select threadID, accountID, thread, timestamp from threads"):
        thread_json = parse_json_maybe(row["thread"]) or {}
        extra = thread_json.get("extra") or {}
        bridge = extra.get("bridge") or {}
        threads[row["threadID"]] = {
            "room_id": row["threadID"],
            "account_id": row["accountID"],
            "title": (
                thread_json.get("title")
                or thread_json.get("name")
                or thread_json.get("displayName")
                or (thread_json.get("partialLastMessage") or {}).get("threadTitle")
            ),
            "type": thread_json.get("type"),
            "protocol": extra.get("protocol") or extra.get("bridgeName") or bridge.get("com.beeper.bridge_name"),
            "timestamp": row["timestamp"],
        }
    return threads


def load_participants(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    if not table_exists(conn, "participants"):
        return {}
    participants: dict[str, dict[str, Any]] = {}
    sql = """
        select room_id, id, full_name, nickname, is_self, is_network_bot
        from participants
        order by is_self asc, full_name is null asc, full_name asc
    """
    for row in conn.execute(sql):
        room_id = row["room_id"]
        entry = participants.setdefault(room_id, {"self": None, "others": []})
        person = {
            "id": row["id"],
            "name": row["nickname"] or row["full_name"] or row["id"],
            "is_network_bot": bool(row["is_network_bot"]),
        }
        if row["is_self"]:
            entry["self"] = person
        elif not row["is_network_bot"]:
            entry["others"].append(person)
    return participants


def contact_title(room_id: str, thread: dict[str, Any], participants: dict[str, Any]) -> str:
    if thread.get("title"):
        return str(thread["title"])
    others = participants.get("others") or []
    if others:
        names = [p["name"] for p in others[:4]]
        suffix = f" +{len(others) - 4}" if len(others) > 4 else ""
        return ", ".join(names) + suffix
    return room_id


def build_record(row: sqlite3.Row, thread: dict[str, Any], participant_group: dict[str, Any]) -> dict[str, Any]:
    payload = parse_json_maybe(row["message"]) or {}
    compact = compact_message_payload(payload)
    text = row["text_content"] or compact.get("text") or ""
    room_id = row["roomID"]
    sender_id = row["senderContactID"] or compact.get("sender_id")
    is_sent_by_me = bool(row["isSentByMe"])
    return {
        "source": "beeper_sqlite",
        "row_id": row["id"],
        "event_id": row["eventID"],
        "room_id": room_id,
        "chat_id": room_id,
        "chat_title": contact_title(room_id, thread, participant_group),
        "account_id": thread.get("account_id"),
        "protocol": row["protocol"] or thread.get("protocol"),
        "thread_type": thread.get("type"),
        "sender_id": sender_id,
        "role": "assistant" if is_sent_by_me else "user",
        "is_sent_by_me": is_sent_by_me,
        "timestamp": row["timestamp"],
        "type": row["type"],
        "text": text,
        "content": text,
        "message": compact,
    }


def iter_message_rows(conn: sqlite3.Connection, last_row_id: int, limit: int | None = None):
    type_placeholders = ",".join("?" for _ in MESSAGE_TYPES)
    sql = f"""
        select id, roomID, eventID, senderContactID, timestamp, isSentByMe,
               protocol, type, text_content, message
        from mx_room_messages
        where id > ?
          and isDeleted = 0
          and type in ({type_placeholders})
        order by id
    """
    params: list[Any] = [last_row_id, *sorted(MESSAGE_TYPES)]
    if limit is not None:
        sql += " limit ?"
        params.append(limit)
    yield from conn.execute(sql, params)


def export_messages(args: argparse.Namespace) -> int:
    started = time.time()
    db_path = Path(args.db).expanduser()
    output_path = Path(args.output)
    state_path = Path(args.state)
    if not db_path.exists():
        raise FileNotFoundError(f"Beeper database not found: {db_path}")

    if args.reset:
        if output_path.exists():
            backup = output_path.with_suffix(output_path.suffix + f".bak-{int(time.time())}")
            output_path.replace(backup)
            log(f"reset backup={backup}")
        if state_path.exists():
            state_path.unlink()

    state = load_json(state_path, {})
    last_row_id = int(state.get("last_row_id", 0))
    previous_total = int(state.get("total_exported_messages") or count_jsonl_rows(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="beeper-export-") as tmp_dir:
        snapshot = Path(tmp_dir) / "index.snapshot.db"
        log(f"snapshot db={db_path}")
        snapshot_database(db_path, snapshot)

        conn = open_readonly(snapshot)
        try:
            if not table_exists(conn, "mx_room_messages"):
                raise RuntimeError("Expected table mx_room_messages was not found in Beeper database.")
            threads = load_threads(conn)
            participants = load_participants(conn)
            total_available = conn.execute(
                "select count(*) from mx_room_messages where id > ?",
                (last_row_id,),
            ).fetchone()[0]
            log(f"scan since_row={last_row_id} raw_newer={total_available:,}")

            written = 0
            latest_row_id = last_row_id
            mode = "a" if last_row_id else "w"
            with output_path.open(mode, encoding="utf-8", newline="\n") as out:
                for row in iter_message_rows(conn, last_row_id, args.limit):
                    room_id = row["roomID"]
                    record = build_record(
                        row,
                        threads.get(room_id, {"room_id": room_id}),
                        participants.get(room_id, {}),
                    )
                    out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    written += 1
                    latest_row_id = int(row["id"])

                    if written % args.checkpoint_every == 0:
                        out.flush()
                        os.fsync(out.fileno())
                        save_json_atomic(state_path, {
                            "last_row_id": latest_row_id,
                            "last_export": utc_now(),
                            "output": str(output_path),
                            "last_run_messages": written,
                            "total_exported_messages": previous_total + written,
                        })
                        if args.debug:
                            log(f"checkpoint +{written:,} latest_row={latest_row_id}")

                out.flush()
                os.fsync(out.fileno())
        finally:
            conn.close()

    total_exported = previous_total + written
    duration_s = round(time.time() - started, 2)
    run_record = {
        "exported_at": utc_now(),
        "previous_row_id": last_row_id,
        "last_row_id": latest_row_id,
        "messages_added": written,
        "raw_candidates": total_available,
        "total_exported_messages": total_exported,
        "duration_s": duration_s,
    }
    history = list(state.get("history", []))
    history.append(run_record)
    save_json_atomic(state_path, {
        "last_row_id": latest_row_id,
        "last_export": run_record["exported_at"],
        "output": str(output_path),
        "previous_row_id": last_row_id,
        "last_run_messages": written,
        "last_run_raw_candidates": total_available,
        "total_exported_messages": total_exported,
        "duration_s": duration_s,
        "history": history[-20:],
    })
    log(
        f"done +{written:,} msgs total={total_exported:,} "
        f"row {last_row_id}->{latest_row_id} raw_newer={total_available:,} "
        f"{duration_s:.2f}s out={output_path} state={state_path}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export Beeper Desktop's local SQLite cache to durable JSONL."
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Path to BeeperTexts/index.db")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSONL path")
    parser.add_argument("--state", default=str(DEFAULT_STATE), help="Resume checkpoint JSON path")
    parser.add_argument("--checkpoint-every", type=int, default=1000, help="Flush/state interval")
    parser.add_argument("--limit", type=int, default=None, help="Optional max rows for testing")
    parser.add_argument("--reset", action="store_true", help="Back up existing output and start over")
    parser.add_argument("--debug", action="store_true", help="Print checkpoint progress")
    return export_messages(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())