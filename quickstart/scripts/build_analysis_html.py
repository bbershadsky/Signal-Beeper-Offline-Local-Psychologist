#!/usr/bin/env python3
"""Build a self-contained interactive HTML report from anonymized conversations.

Inputs: conversations.jsonl (post-redaction) and the redaction report.
Output: a single offline HTML file with embedded data + vanilla SVG charts.

Designed for the airgapped target: no external CDN, no fonts, no analytics.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# psych_metrics lives next to this script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from psych_metrics import analyze as psych_analyze, hash_contact_fields  # noqa: E402


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(level: str, msg: str) -> None:
    print(f"[{ts()}][analysis-html][{level}] {msg}")


WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")
REDACTION_TOKEN_RE = re.compile(r"\[[A-Z][A-Z_]*(?:_[0-9a-f]+)?\]")

STOPWORDS = {
    # Common English function words; not exhaustive but enough to surface
    # interesting terms in a casual chat corpus.
    "the","a","an","and","or","but","if","then","else","when","while","of","to",
    "in","on","at","for","with","by","from","as","is","are","was","were","be",
    "been","being","have","has","had","do","does","did","done","doing","not",
    "no","yes","this","that","these","those","there","here","it","its","it's",
    "i","im","i'm","ive","i've","id","i'd","ill","i'll","my","mine","me","you",
    "your","yours","you're","youre","u","ur","we","our","ours","they","their",
    "them","theirs","he","him","his","she","her","hers","what","which","who",
    "whom","why","how","whose","so","just","like","get","got","gets","getting",
    "go","going","goes","gonna","wanna","gotta","kinda","sorta","ok","okay",
    "yeah","yea","ya","yep","nope","nah","hi","hey","hello","ha","haha","lol",
    "lmao","tho","though","also","really","very","much","too","more","most",
    "less","than","then","one","two","three","some","any","all","every","each",
    "few","many","such","other","another","new","old","right","left","up","down",
    "out","over","under","into","onto","off","again","still","only","even","ever",
    "never","always","sometimes","often","maybe","probably","definitely","kinda",
    "well","actually","basically","literally","seriously","gonna","wanna","cant",
    "can't","cannot","wont","won't","dont","don't","didnt","didn't","doesnt",
    "doesn't","isnt","isn't","arent","aren't","wasnt","wasn't","werent","weren't",
    "should","shouldn't","shouldnt","could","couldn't","couldnt","would","wouldn't",
    "wouldnt","might","may","must","shall","will","won't","wont","make","makes",
    "made","making","take","takes","took","taken","taking","come","comes","came",
    "coming","know","knows","knew","known","knowing","think","thinks","thought",
    "thinking","say","says","said","saying","see","sees","saw","seen","seeing",
    "want","wants","wanted","wanting","need","needs","needed","needing","try",
    "tries","tried","trying","feel","feels","felt","feeling","look","looks",
    "looked","looking","work","works","worked","working","time","day","days",
    "now","today","tomorrow","yesterday","year","years","week","weeks","month",
    "months","second","seconds","minute","minutes","hour","hours","good","bad",
    "great","nice","cool","fine","sure","sorry","thanks","thank","please","tbh",
    "imo","idk","af","yo","bro","dude","man","oh","ah","huh","hmm","mhm","mm",
    "btw","fr","rn","ya'll","yall","ok.","okay.","s","t","d","ll","re","ve","m",
    "edit","https","http","www","com","org","net",
    "can","about","that's","there's","here's","let","lets","let's","put","puts",
    "way","ways","thing","things","stuff","bit","kind","type","point","part",
    "lot","lots","sort","seem","seems","seemed","look","looking","feel","felt",
    "want","wanted","wanting","mean","means","meant","keep","kept","keeping",
    "find","found","finding","give","gave","given","giving","tell","tells","told",
    "telling","ask","asks","asked","asking","talk","talks","talked","talking",
    "use","used","using","uses","run","runs","ran","running","start","started",
    "starts","starting","stop","stops","stopped","stopping","help","helps","helped",
    "helping","etc","oh","really","real","pretty","quite","rather","else",
    "first","last","next","whole","everything","anything","nothing","something",
}


def safe_int_ms(v: Any) -> int | None:
    if not isinstance(v, (int, float)):
        return None
    if v <= 0:
        return None
    if v > 1e16:
        return None
    return int(v)


def build_per_contact(convos: list[dict], *, include_preview: bool = True) -> list[dict]:
    rows: list[dict] = []
    for c in convos:
        contact = c.get("contact", "[CONTACT_UNKNOWN]")
        messages = c.get("messages", []) or []
        roles = Counter(m.get("role", "user") for m in messages)
        chars = [len(m.get("content", "") or "") for m in messages]
        words_per_msg = [len((m.get("content", "") or "").split()) for m in messages]
        timestamps = sorted(t for t in (safe_int_ms(m.get("timestamp")) for m in messages) if t)

        # Median response gap (in seconds) when role flips between adjacent messages.
        gaps_seconds: list[float] = []
        prev: dict | None = None
        for m in sorted(messages, key=lambda x: safe_int_ms(x.get("timestamp")) or 0):
            if prev is not None and m.get("role") != prev.get("role"):
                t_prev = safe_int_ms(prev.get("timestamp"))
                t_curr = safe_int_ms(m.get("timestamp"))
                if t_prev and t_curr and t_curr > t_prev:
                    gaps_seconds.append((t_curr - t_prev) / 1000.0)
            prev = m

        median_gap_s = None
        if gaps_seconds:
            gaps_seconds.sort()
            median_gap_s = gaps_seconds[len(gaps_seconds) // 2]

        row = {
            "contact": contact,
            "messages": len(messages),
            "assistant": roles.get("assistant", 0),
            "user": roles.get("user", 0),
            "avg_chars": round(sum(chars) / len(chars), 1) if chars else 0.0,
            "avg_words": round(sum(words_per_msg) / len(words_per_msg), 1) if words_per_msg else 0.0,
            "total_words": sum(words_per_msg),
            "first_ts_ms": timestamps[0] if timestamps else None,
            "last_ts_ms": timestamps[-1] if timestamps else None,
            "median_response_gap_s": median_gap_s,
            "preview": [],
        }
        if include_preview:
            row["preview"] = [
                {
                    "role": m.get("role"),
                    "ts": safe_int_ms(m.get("timestamp")),
                    "content": (m.get("content") or "")[:240],
                }
                for m in messages[:6]
            ]
        rows.append(row)
    rows.sort(key=lambda r: r["messages"], reverse=True)
    return rows


def time_buckets(messages: list[dict]) -> dict[str, Any]:
    """Bucket messages by month, day-of-week, hour-of-day, and an hour×day heatmap."""
    by_month: Counter[str] = Counter()
    by_dow: Counter[int] = Counter()
    by_hour: Counter[int] = Counter()
    heatmap: dict[tuple[int, int], int] = defaultdict(int)

    for m in messages:
        t = safe_int_ms(m.get("timestamp"))
        if not t:
            continue
        dt = datetime.fromtimestamp(t / 1000.0, tz=timezone.utc)
        by_month[dt.strftime("%Y-%m")] += 1
        by_dow[dt.weekday()] += 1  # 0=Mon
        by_hour[dt.hour] += 1
        heatmap[(dt.weekday(), dt.hour)] += 1

    months_sorted = sorted(by_month.items())
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return {
        "by_month": [{"label": k, "value": v} for k, v in months_sorted],
        "by_dow": [{"label": dow_labels[i], "value": by_dow.get(i, 0)} for i in range(7)],
        "by_hour": [{"label": f"{h:02d}", "value": by_hour.get(h, 0)} for h in range(24)],
        "heatmap": [
            {"dow": dow, "hour": hr, "value": heatmap.get((dow, hr), 0)}
            for dow in range(7)
            for hr in range(24)
        ],
        "dow_labels": dow_labels,
    }


def length_histogram(messages: list[dict], bins: list[int]) -> list[dict]:
    counts = [0] * (len(bins) + 1)
    for m in messages:
        words = len((m.get("content") or "").split())
        placed = False
        for i, edge in enumerate(bins):
            if words <= edge:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    out: list[dict] = []
    prev = 0
    for i, edge in enumerate(bins):
        out.append({"label": f"{prev + 1 if prev else 1}-{edge}", "value": counts[i]})
        prev = edge
    out.append({"label": f"{bins[-1] + 1}+", "value": counts[-1]})
    return out


def top_words(messages: list[dict], n: int = 60) -> list[dict]:
    counter: Counter[str] = Counter()
    for m in messages:
        text = (m.get("content") or "")
        text = REDACTION_TOKEN_RE.sub(" ", text)
        for w in WORD_RE.findall(text):
            wl = w.lower()
            if wl in STOPWORDS or len(wl) < 2:
                continue
            counter[wl] += 1
    return [{"word": w, "count": c} for w, c in counter.most_common(n)]


def redaction_token_breakdown(messages: list[dict]) -> dict[str, int]:
    """Count how many times each redaction *token* appears in the rendered text.

    This is independent of the redactor's own counter (which counts pre-redaction
    matches) and tells us how many tokens actually survived into the corpus.
    """
    counts: Counter[str] = Counter()
    for m in messages:
        for tok in REDACTION_TOKEN_RE.findall(m.get("content") or ""):
            counts[tok] += 1
    return dict(counts.most_common())


def assemble_payload(
    convos: list[dict],
    redaction_report: dict,
    source_paths: dict[str, str],
    *,
    include_examples: bool = True,
    safe_export: bool = False,
    hash_contacts: bool = False,
) -> dict:
    all_messages: list[dict] = []
    for c in convos:
        for m in c.get("messages", []) or []:
            all_messages.append(m)

    role_counts = Counter(m.get("role", "user") for m in all_messages)
    word_total = sum(len((m.get("content") or "").split()) for m in all_messages)
    char_total = sum(len(m.get("content") or "") for m in all_messages)

    timestamps = sorted(
        t for t in (safe_int_ms(m.get("timestamp")) for m in all_messages) if t
    )
    first_ms = timestamps[0] if timestamps else None
    last_ms = timestamps[-1] if timestamps else None
    span_days = (
        (last_ms - first_ms) / 86400000.0 if (first_ms and last_ms) else None
    )

    payload = {
        "generated_at_utc": ts(),
        "sources": source_paths,
        "global": {
            "conversations": len(convos),
            "messages": len(all_messages),
            "assistant_messages": role_counts.get("assistant", 0),
            "user_messages": role_counts.get("user", 0),
            "total_words": word_total,
            "total_chars": char_total,
            "first_ts_ms": first_ms,
            "last_ts_ms": last_ms,
            "span_days": round(span_days, 1) if span_days else None,
            "messages_per_day": (
                round(len(all_messages) / span_days, 1) if span_days and span_days > 0 else None
            ),
        },
        "per_contact": build_per_contact(convos, include_preview=not safe_export),
        "time": time_buckets(all_messages),
        "length_histogram": length_histogram(
            all_messages, [5, 10, 20, 40, 80, 160, 320]
        ),
        "top_words": [] if safe_export else top_words(all_messages, 60),
        "redaction_tokens_in_corpus": redaction_token_breakdown(all_messages),
        "redaction_report": redaction_report,
        "psychology": psych_analyze(
            convos,
            include_examples=include_examples,
            safe_export=safe_export,
            hash_contacts=hash_contacts,
        ),
    }
    if safe_export or hash_contacts:
        payload = hash_contact_fields(payload)
    return payload


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Signal Conversation Analysis</title>
<style>
:root {
  --bg: #0f1115; --panel: #161a22; --panel-2: #1c2230; --border: #232a39;
  --fg: #e6edf3; --muted: #8b95a7; --accent: #7aa2f7; --accent-2: #9ece6a;
  --warn: #e0af68; --bad: #f7768e; --good: #73daca;
}
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, Ubuntu, "Helvetica Neue", Arial, sans-serif; background: var(--bg); color: var(--fg); }
header { padding: 24px 32px; border-bottom: 1px solid var(--border); background: var(--panel); }
header h1 { margin: 0 0 4px; font-size: 20px; font-weight: 600; }
header .meta { color: var(--muted); font-size: 12px; }
nav { display: flex; gap: 4px; padding: 0 24px; background: var(--panel); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10; }
nav button { background: transparent; color: var(--muted); border: none; padding: 12px 14px; font: inherit; cursor: pointer; border-bottom: 2px solid transparent; }
nav button:hover { color: var(--fg); }
nav button.active { color: var(--fg); border-bottom-color: var(--accent); }
main { padding: 24px 32px 48px; max-width: 1400px; margin: 0 auto; }
section { display: none; }
section.active { display: block; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }
.card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; }
.card .label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
.card .value { font-size: 22px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; }
.card .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
.panel { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px 20px; margin-bottom: 24px; }
.panel h2 { margin: 0 0 12px; font-size: 15px; font-weight: 600; color: var(--fg); }
.panel .desc { color: var(--muted); font-size: 12px; margin: -4px 0 12px; }
.row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 900px) { .row { grid-template-columns: 1fr; } }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 13px; }
table th, table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
table th { color: var(--muted); font-weight: 600; cursor: pointer; user-select: none; white-space: nowrap; }
table th:hover { color: var(--fg); }
table th.sorted-asc::after { content: " \25B2"; color: var(--accent); }
table th.sorted-desc::after { content: " \25BC"; color: var(--accent); }
table tbody tr:hover { background: var(--panel-2); }
.contact-tag { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--accent); font-size: 12px; }
.role-pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
.role-pill.assistant { background: rgba(122, 162, 247, 0.15); color: var(--accent); }
.role-pill.user      { background: rgba(158, 206, 106, 0.15); color: var(--accent-2); }
details { background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 8px 12px; margin-top: 8px; }
details summary { cursor: pointer; color: var(--muted); font-size: 12px; }
details[open] summary { color: var(--fg); }
.preview-msg { padding: 6px 8px; border-left: 2px solid var(--border); margin-top: 6px; }
.preview-msg.assistant { border-left-color: var(--accent); }
.preview-msg.user { border-left-color: var(--accent-2); }
.preview-msg .who { font-size: 11px; color: var(--muted); margin-bottom: 2px; }
.preview-msg .what { white-space: pre-wrap; word-wrap: break-word; font-size: 13px; }
svg { display: block; max-width: 100%; height: auto; }
.axis text { fill: var(--muted); font-size: 11px; }
.axis line, .axis path { stroke: var(--border); }
.bar { fill: var(--accent); }
.bar.alt { fill: var(--accent-2); }
.line { fill: none; stroke: var(--accent); stroke-width: 1.6; }
.dot { fill: var(--accent); }
.heat-cell { stroke: var(--bg); stroke-width: 1; }
.legend { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 11px; margin-top: 6px; }
.legend .swatch { width: 12px; height: 12px; border-radius: 2px; }
.muted { color: var(--muted); }
.search { width: 100%; max-width: 320px; padding: 6px 10px; background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; color: var(--fg); font: inherit; margin-bottom: 8px; }
.wordcloud { display: flex; flex-wrap: wrap; gap: 6px 12px; padding: 4px 0; }
.wordcloud span { display: inline-flex; align-items: baseline; gap: 4px; }
.wordcloud .count { color: var(--muted); font-size: 11px; }
.disclaimer { background: rgba(224, 175, 104, 0.08); border: 1px solid rgba(224, 175, 104, 0.3); border-radius: 6px; padding: 10px 14px; color: var(--warn); font-size: 12px; margin-bottom: 16px; }
.score-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 24px; }
.score-card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; position: relative; border-left: 3px solid var(--border); }
.score-card.good  { border-left-color: var(--good); }
.score-card.amber { border-left-color: var(--warn); }
.score-card.red   { border-left-color: var(--bad); }
.score-card .label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
.score-card .value { font-size: 22px; font-weight: 600; margin-top: 4px; font-variant-numeric: tabular-nums; }
.score-card .band { display: inline-block; font-size: 10px; padding: 1px 8px; border-radius: 999px; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.04em; font-weight: 600; }
.score-card.good  .band { background: rgba(115, 218, 202, 0.15); color: var(--good); }
.score-card.amber .band { background: rgba(224, 175, 104, 0.15); color: var(--warn); }
.score-card.red   .band { background: rgba(247, 118, 142, 0.15); color: var(--bad); }
.score-card .why { color: var(--muted); font-size: 12px; margin-top: 8px; line-height: 1.45; }
.score-card .healthy { color: var(--muted); font-size: 11px; margin-top: 4px; font-style: italic; }
.rec { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px 18px; margin-bottom: 12px; border-left: 3px solid var(--border); }
.rec.good  { border-left-color: var(--good); }
.rec.amber { border-left-color: var(--warn); }
.rec.red   { border-left-color: var(--bad); }
.rec .head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.rec .severity { font-size: 10px; padding: 1px 8px; border-radius: 999px; text-transform: uppercase; font-weight: 700; letter-spacing: 0.04em; }
.rec.good  .severity { background: rgba(115, 218, 202, 0.15); color: var(--good); }
.rec.amber .severity { background: rgba(224, 175, 104, 0.15); color: var(--warn); }
.rec.red   .severity { background: rgba(247, 118, 142, 0.15); color: var(--bad); }
.rec h3 { margin: 0; font-size: 15px; font-weight: 600; }
.rec .metric { color: var(--accent); font-size: 12px; margin-top: 6px; font-variant-numeric: tabular-nums; }
.rec .guidance { color: var(--fg); font-size: 13px; margin-top: 8px; line-height: 1.55; }
.rec .examples-label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; margin-top: 10px; }
.rec .example { background: var(--panel-2); border-left: 2px solid var(--border); padding: 6px 10px; margin-top: 6px; font-size: 12px; border-radius: 0 4px 4px 0; }
.rec .example .who { color: var(--muted); font-size: 11px; margin-bottom: 2px; }
.insight-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }
.insight-card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
.insight-card h3 { margin: 0 0 6px; font-size: 14px; }
.insight-card .evidence { color: var(--accent); font-size: 12px; font-variant-numeric: tabular-nums; margin-bottom: 6px; }
.insight-card .meaning { color: var(--muted); font-size: 12px; line-height: 1.45; }
.virtue-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-top: 12px; }
.virtue { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }
.virtue .top { display: flex; justify-content: space-between; gap: 10px; align-items: baseline; }
.virtue .name { font-weight: 600; }
.virtue .score { color: var(--accent); font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; }
.meter { height: 7px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; margin: 8px 0; }
.meter span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), var(--good)); }
.practice { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; margin-top: 10px; }
.practice h3 { margin: 0 0 4px; font-size: 14px; }
.practice .when { color: var(--warn); font-size: 12px; margin-bottom: 6px; }
.practice .script { color: var(--fg); font-size: 13px; line-height: 1.5; }
.practice .metric { color: var(--muted); font-size: 11px; margin-top: 6px; }
.steps { margin: 8px 0 0; padding-left: 20px; }
.steps li { margin: 4px 0; }
.pill-row { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
.pill { display: inline-block; border: 1px solid var(--border); background: var(--panel-2); color: var(--muted); border-radius: 999px; padding: 3px 9px; font-size: 11px; }
.focus-callout { background: rgba(122, 162, 247, 0.10); border: 1px solid rgba(122, 162, 247, 0.35); border-radius: 8px; padding: 12px 14px; margin-bottom: 14px; }
.focus-callout strong { color: var(--accent); }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 12px; }
.kpi { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.kpi .k { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi .v { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; margin-top: 2px; }
.lab { background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.lab .lab-top { display: flex; justify-content: space-between; gap: 10px; align-items: baseline; }
.lab .lab-name { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }
.lab .lab-value { font-size: 18px; font-weight: 700; font-variant-numeric: tabular-nums; }
.lab .lab-bar { position: relative; height: 10px; border-radius: 999px; margin: 8px 0 6px; background: rgba(255,255,255,0.08); overflow: hidden; }
.lab .lab-range { position: absolute; top: 0; height: 10px; border-radius: 999px; overflow: hidden; }
.lab .lab-fill { position: absolute; top: 0; height: 10px; background: linear-gradient(90deg, rgba(247,118,142,0.65), rgba(224,175,104,0.72) 50%, rgba(115,218,202,0.72)); }
.lab .lab-marker { position: absolute; top: -3px; width: 3px; height: 16px; border-radius: 2px; background: var(--fg); box-shadow: 0 0 0 1px rgba(0,0,0,0.4); }
.lab .lab-average { position: absolute; top: 0; width: 2px; height: 10px; background: rgba(255,255,255,0.45); }
.lab .lab-meta { color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; display: flex; justify-content: space-between; gap: 10px; }
.lab .lab-delta.high { color: var(--good); }
.lab .lab-delta.low { color: var(--warn); }
.lab .lab-delta.neutral { color: var(--muted); }
.matrix-legend { color: var(--muted); font-size: 12px; margin-top: 8px; }
.prompt-list { margin: 0; padding-left: 20px; }
.prompt-list li { margin: 6px 0; line-height: 1.45; }
.mini-title { margin: 0 0 8px; font-size: 13px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.prompt-box { width: 100%; min-height: 420px; white-space: pre-wrap; background: var(--panel-2); color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 14px; font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; overflow: auto; }
.pdf-btn { border: 1px solid var(--border); background: var(--panel-2); color: var(--fg); border-radius: 6px; padding: 7px 12px; font: inherit; cursor: pointer; }
.pdf-btn:hover { border-color: var(--accent); color: var(--accent); }
.delta { font-variant-numeric: tabular-nums; }
.delta.improving { color: var(--good); }
.delta.regressing { color: var(--bad); }
.delta.flat { color: var(--muted); }
footer { color: var(--muted); font-size: 11px; padding: 12px 32px 24px; }
@media print {
  @page { margin: 0.35in; }
  body.print-psychology { background: #fff; color: #111; }
  body.print-psychology header,
  body.print-psychology nav,
  body.print-psychology footer,
  body.print-psychology .pdf-btn,
  body.print-psychology .no-print { display: none !important; }
  body.print-psychology main {
    max-width: none;
    padding: 0 !important;
    margin: 0 !important;
  }
  body.print-psychology main section { display: none !important; }
  body.print-psychology #tab-psychology { display: block !important; }
  body.print-psychology #tab-psychology > .panel { margin-bottom: 10px; }
  body.print-psychology .panel,
  body.print-psychology .card,
  body.print-psychology .score-card,
  body.print-psychology .rec,
  body.print-psychology .practice,
  body.print-psychology .insight-card,
  body.print-psychology .lab,
  body.print-psychology .kpi {
    background: #fff !important;
    color: #111 !important;
    border: 1px solid #bbb !important;
    break-inside: avoid;
  }
  body.print-psychology .panel { padding: 10px 12px !important; margin-bottom: 10px !important; }
  body.print-psychology .score-grid,
  body.print-psychology .virtue-grid,
  body.print-psychology .insight-grid,
  body.print-psychology .kpi-grid { gap: 6px !important; margin-bottom: 8px !important; }
  body.print-psychology .desc,
  body.print-psychology .why,
  body.print-psychology .meaning,
  body.print-psychology .script { line-height: 1.3 !important; }
}
</style>
</head>
<body>
<header>
  <h1>Signal Conversation Analysis</h1>
  <div class="meta" id="meta-line"></div>
</header>
<nav id="nav"></nav>
<main>
  <section id="tab-overview" class="active"></section>
  <section id="tab-contacts"></section>
  <section id="tab-content"></section>
  <section id="tab-psychology"></section>
  <section id="tab-redactions"></section>
</main>
<footer>Self-contained offline report. No external resources loaded.</footer>

<script id="payload" type="application/json">__PAYLOAD_JSON__</script>
<script>
"use strict";

const DATA = JSON.parse(document.getElementById("payload").textContent);

// ---------- helpers ----------
function el(tag, attrs, ...children) {
  const e = document.createElement(tag);
  if (attrs) {
    for (const k in attrs) {
      if (k === "class") e.className = attrs[k];
      else if (k === "style") Object.assign(e.style, attrs[k]);
      else if (k.startsWith("on") && typeof attrs[k] === "function") e.addEventListener(k.slice(2), attrs[k]);
      else e.setAttribute(k, attrs[k]);
    }
  }
  for (const c of children) {
    if (c == null || c === false) continue;
    if (Array.isArray(c)) c.forEach(x => x != null && e.append(x.nodeType ? x : document.createTextNode(String(x))));
    else e.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return e;
}
function svgEl(tag, attrs) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
}
function fmt(n) {
  if (n == null) return "—";
  if (typeof n !== "number") return n;
  if (Math.abs(n) >= 1000) return n.toLocaleString();
  return Number.isInteger(n) ? n.toString() : n.toFixed(1);
}
function fmtRate(n) {
  if (n == null) return "—";
  if (typeof n !== "number") return n;
  if (n === 0) return "-";
  if (Math.abs(n) < 0.001) return "<0.001";
  if (Math.abs(n) < 0.01) return n.toFixed(4);
  return n.toFixed(3);
}
function fmtMetricValue(n, key) {
  if (n == null) return "—";
  if (typeof n !== "number") return n;
  if (key && key.endsWith("_per_msg")) {
    if (n === 0) return "-";
    return `${fmtRate(n)}/msg · ${(n * 1000).toFixed(1)}/1k`;
  }
  if (key && (key.includes("score") || key === "score")) return `${fmt(n)}/100`;
  return fmtRate(n);
}
function fmtSignedDelta(n) {
  if (n == null || typeof n !== "number") return "—";
  if (Math.abs(n) < 0.001) return "0";
  if (Math.abs(n) < 0.01) return `${n >= 0 ? "+" : ""}${n.toFixed(4)}`;
  return `${n >= 0 ? "+" : ""}${n.toFixed(3)}`;
}
function clampPct(n) {
  return Math.max(0, Math.min(100, n));
}
function referenceAverageFor(key, value) {
  if (!key) return typeof value === "number" && value <= 1 ? 0.05 : 50;
  if (key.includes("ratio")) return 1.0;
  if (key.endsWith("_per_msg")) return 0.05;
  if (key.includes("score") || key === "score") return 50;
  if (typeof value === "number" && value <= 1) return 0.05;
  return 50;
}
function rangeMaxFor(key, value, avg) {
  if (key && (key.includes("score") || key === "score")) return 100;
  if (key && key.includes("ratio")) return Math.max(2, avg * 2, value * 1.25);
  if (key && key.endsWith("_per_msg")) return Math.max(0.2, avg * 3, value * 1.25);
  if (typeof value === "number" && value <= 1) return Math.max(0.2, avg * 3, value * 1.25);
  return Math.max(100, avg * 2, value * 1.25);
}
function labMetric(label, value, opts) {
  opts = opts || {};
  const key = opts.key || "";
  const avg = opts.avg != null ? opts.avg : referenceAverageFor(key, value);
  const max = opts.max != null ? opts.max : rangeMaxFor(key, value, avg);
  const marker = max ? clampPct((Number(value) || 0) / max * 100) : 0;
  const avgMarker = max ? clampPct((Number(avg) || 0) / max * 100) : 0;
  const fillLeft = Math.min(marker, avgMarker);
  const fillWidth = Math.abs(marker - avgMarker);
  const fillInnerLeft = fillWidth > 0 ? -(fillLeft / fillWidth) * 100 : 0;
  const fillInnerWidth = fillWidth > 0 ? (100 / fillWidth) * 100 : 0;
  const delta = (Number(value) || 0) - (Number(avg) || 0);
  const isBetterHigh = !opts.lowerBetter;
  const deltaClass = Math.abs(delta) < Math.max(max * 0.02, 0.00001)
    ? "neutral"
    : (delta > 0) === isBetterHigh ? "high" : "low";
  const deltaText = `${fmtSignedDelta(delta)} vs avg ${fmtMetricValue(avg, key)}`;
  const maxText = key === "score" && max === 100 ? "100" : fmtMetricValue(max, key);
  return el("div", { class: "lab" },
    el("div", { class: "lab-top" },
      el("div", { class: "lab-name" }, label),
      el("div", { class: "lab-value" }, fmtMetricValue(value, key))
    ),
    el("div", { class: "lab-bar" },
      el("span", { class: "lab-range", style: { left: fillLeft + "%", width: fillWidth + "%" } },
        el("span", { class: "lab-fill", style: { left: fillInnerLeft + "%", width: fillInnerWidth + "%" } })
      ),
      el("span", { class: "lab-average", style: { left: avgMarker + "%" } }),
      el("span", { class: "lab-marker", style: { left: marker + "%" } })
    ),
    el("div", { class: "lab-meta" },
      el("span", null, `range 0-${maxText}`),
      el("span", { class: "lab-delta " + deltaClass }, deltaText)
    )
  );
}
function scorecardLabOptions(card) {
  const refs = {
    empathy: { avg: 0.045, max: 0.12 },
    attunement: { avg: 0.35, max: 1.0 },
    curiosity: { avg: 0.14, max: 0.35 },
    distortion: { avg: 0.10, max: 0.25, lowerBetter: true },
    self_other: { avg: 1.5, max: 4.0, lowerBetter: true },
    repair: { avg: 0.035, max: 0.10 },
    valence: { avg: 0.05, max: 0.35 },
    granularity: { avg: 16, max: 35 },
    insight: { avg: 0.075, max: 0.18 },
  };
  return { ...(refs[card.key] || {}), key: card.key };
}
function fmtDate(ms) {
  if (!ms) return "—";
  const d = new Date(ms);
  return d.toISOString().slice(0, 10);
}
function fmtDuration(seconds) {
  if (seconds == null) return "—";
  if (seconds < 60) return seconds.toFixed(0) + "s";
  if (seconds < 3600) return (seconds / 60).toFixed(1) + "m";
  if (seconds < 86400) return (seconds / 3600).toFixed(1) + "h";
  return (seconds / 86400).toFixed(1) + "d";
}

// ---------- charts ----------
function barChart(parent, data, opts) {
  opts = opts || {};
  const W = opts.width  || 720;
  const H = opts.height || 220;
  const pad = { top: 8, right: 12, bottom: 36, left: 44 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;
  const max = Math.max(1, ...data.map(d => d.value));
  const bw = innerW / Math.max(1, data.length);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });

  // y-axis ticks
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const v = (max * i) / yTicks;
    const y = pad.top + innerH - (v / max) * innerH;
    svg.appendChild(svgEl("line", {
      x1: pad.left, y1: y, x2: pad.left + innerW, y2: y,
      stroke: "var(--border)", "stroke-dasharray": "2 4"
    }));
    const t = svgEl("text", { x: pad.left - 6, y: y + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11 });
    t.textContent = fmt(Math.round(v));
    svg.appendChild(t);
  }

  data.forEach((d, i) => {
    const h = (d.value / max) * innerH;
    const x = pad.left + i * bw + Math.max(0, bw * 0.1);
    const y = pad.top + innerH - h;
    const rect = svgEl("rect", {
      x, y,
      width: Math.max(1, bw * 0.8),
      height: Math.max(0, h),
      class: "bar" + (opts.alt ? " alt" : ""),
      rx: 2
    });
    rect.appendChild(svgEl("title")).textContent = `${d.label}: ${fmt(d.value)}`;
    svg.appendChild(rect);

    if (data.length <= 24 || i % Math.ceil(data.length / 12) === 0) {
      const t = svgEl("text", {
        x: pad.left + i * bw + bw / 2, y: H - pad.bottom + 16,
        "text-anchor": "middle", fill: "var(--muted)", "font-size": 11
      });
      t.textContent = d.label;
      svg.appendChild(t);
    }
  });

  parent.appendChild(svg);
}

function lineChart(parent, data, opts) {
  opts = opts || {};
  if (!data || !data.length) {
    parent.appendChild(el("div", { class: "muted" }, "No data for this chart."));
    return;
  }
  const W = opts.width  || 720;
  const H = opts.height || 220;
  const pad = { top: 8, right: 12, bottom: 36, left: 44 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;
  const vals = data.map(d => Number(d.value) || 0);
  const rawMax = Math.max(0, ...vals);
  const max = rawMax > 0 ? rawMax * 1.08 : 1;
  const xStep = innerW / Math.max(1, data.length - 1);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });

  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const v = (max * i) / yTicks;
    const y = pad.top + innerH - (v / max) * innerH;
    svg.appendChild(svgEl("line", {
      x1: pad.left, y1: y, x2: pad.left + innerW, y2: y,
      stroke: "var(--border)", "stroke-dasharray": "2 4"
    }));
    const t = svgEl("text", { x: pad.left - 6, y: y + 4, "text-anchor": "end", fill: "var(--muted)", "font-size": 11 });
    if (rawMax < 1) t.textContent = v.toFixed(3);
    else if (rawMax < 10) t.textContent = v.toFixed(2);
    else t.textContent = fmt(Math.round(v));
    svg.appendChild(t);
  }

  const points = data.map((d, i) => [pad.left + i * xStep, pad.top + innerH - (d.value / max) * innerH]);
  const path = svgEl("path", {
    d: points.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" "),
    class: "line"
  });
  svg.appendChild(path);

  data.forEach((d, i) => {
    const c = svgEl("circle", { cx: points[i][0], cy: points[i][1], r: 2.5, class: "dot" });
    c.appendChild(svgEl("title")).textContent = `${d.label}: ${fmt(d.value)}`;
    svg.appendChild(c);
  });

  const labelEvery = Math.max(1, Math.ceil(data.length / 8));
  data.forEach((d, i) => {
    if (i % labelEvery !== 0 && i !== data.length - 1) return;
    const t = svgEl("text", {
      x: pad.left + i * xStep, y: H - pad.bottom + 16,
      "text-anchor": "middle", fill: "var(--muted)", "font-size": 11
    });
    t.textContent = d.label;
    svg.appendChild(t);
  });

  parent.appendChild(svg);
}

function heatmap(parent, cells, dowLabels) {
  const cols = 24, rows = 7;
  const cell = 22, padL = 36, padT = 18;
  const W = padL + cols * cell + 8;
  const H = padT + rows * cell + 24;
  const max = Math.max(1, ...cells.map(c => c.value));
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });

  for (let h = 0; h < cols; h++) {
    if (h % 3 !== 0) continue;
    const t = svgEl("text", {
      x: padL + h * cell + cell / 2, y: padT - 4,
      "text-anchor": "middle", fill: "var(--muted)", "font-size": 10
    });
    t.textContent = String(h).padStart(2, "0");
    svg.appendChild(t);
  }
  for (let d = 0; d < rows; d++) {
    const t = svgEl("text", {
      x: padL - 6, y: padT + d * cell + cell / 2 + 3,
      "text-anchor": "end", fill: "var(--muted)", "font-size": 11
    });
    t.textContent = dowLabels[d];
    svg.appendChild(t);
  }

  cells.forEach(c => {
    const intensity = c.value / max;
    const fill = intensity === 0
      ? "rgba(255,255,255,0.04)"
      : `rgba(122,162,247,${0.15 + intensity * 0.85})`;
    const r = svgEl("rect", {
      x: padL + c.hour * cell + 1,
      y: padT + c.dow * cell + 1,
      width: cell - 2, height: cell - 2,
      class: "heat-cell", rx: 2, fill
    });
    r.appendChild(svgEl("title")).textContent =
      `${dowLabels[c.dow]} ${String(c.hour).padStart(2, "0")}:00 — ${fmt(c.value)} messages`;
    svg.appendChild(r);
  });

  parent.appendChild(svg);
}

// ---------- tables ----------
function sortableTable(rows, columns, opts) {
  opts = opts || {};
  const wrap = el("div");
  let search = "";
  let sortKey = opts.defaultSort || columns[0].key;
  let sortDir = opts.defaultDir || "desc";

  if (opts.searchable) {
    const input = el("input", {
      type: "search", placeholder: opts.searchPlaceholder || "Filter…",
      class: "search",
      oninput: (ev) => { search = ev.target.value.toLowerCase(); render(); }
    });
    wrap.appendChild(input);
  }

  const tableEl = el("table");
  wrap.appendChild(tableEl);

  function render() {
    tableEl.innerHTML = "";
    const thead = el("thead");
    const tr = el("tr");
    columns.forEach(col => {
      const th = el("th", {
        onclick: () => {
          if (sortKey === col.key) sortDir = sortDir === "asc" ? "desc" : "asc";
          else { sortKey = col.key; sortDir = col.defaultDir || "desc"; }
          render();
        }
      }, col.label);
      if (sortKey === col.key) th.classList.add(sortDir === "asc" ? "sorted-asc" : "sorted-desc");
      tr.appendChild(th);
    });
    thead.appendChild(tr);
    tableEl.appendChild(thead);

    const tbody = el("tbody");
    let visible = rows.slice();
    if (search) {
      visible = visible.filter(r =>
        columns.some(c => String(r[c.key] ?? "").toLowerCase().includes(search))
      );
    }
    visible.sort((a, b) => {
      const va = a[sortKey], vb = b[sortKey];
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      const cmp = (typeof va === "number" && typeof vb === "number")
        ? va - vb
        : String(va).localeCompare(String(vb));
      return sortDir === "asc" ? cmp : -cmp;
    });

    for (const row of visible) {
      const tr2 = el("tr");
      columns.forEach(col => {
        const cell = el("td");
        if (col.render) cell.appendChild(col.render(row));
        else cell.textContent = col.key === "messages" || col.key === "assistant" || col.key === "user" || col.key === "total_words"
          ? fmt(row[col.key])
          : (row[col.key] ?? "—");
        tr2.appendChild(cell);
      });
      tbody.appendChild(tr2);
    }
    tableEl.appendChild(tbody);
  }
  render();
  return wrap;
}

// ---------- sections ----------
function statCard(label, value, sub) {
  return el("div", { class: "card" },
    el("div", { class: "label" }, label),
    el("div", { class: "value" }, fmt(value)),
    sub != null ? el("div", { class: "sub" }, sub) : null
  );
}

function metricGridFromObject(obj, limit) {
  const grid = el("div", { class: "kpi-grid" });
  for (const [key, value] of Object.entries(obj || {}).slice(0, limit || 8)) {
    if (typeof value !== "number") continue;
    grid.appendChild(labMetric(key.replaceAll("_", " "), value, { key }));
  }
  return grid;
}

function buildBestVersionSystemPrompt() {
  const psy = DATA.psychology || {};
  const you = psy.you || {};
  const scorecard = psy.scorecard || [];
  const recs = psy.recommendations || [];
  const attachment = psy.attachment || {};
  const stoicism = psy.stoicism || {};
  const philosophy = psy.philosophy_analysis || {};
  const localPractice = psy.local_practice_metrics || {};
  const values = psy.values_analysis || {};
  const humor = psy.humor_analysis || {};
  const action = psy.actionability_analysis || {};
  const portfolio = psy.portfolio_analysis || {};
  const prompts = psy.journaling_prompts || {};
  const topValues = (values.radar || []).slice(0, 6).map(v => `${v.label} (${v.value})`).join(", ") || "not enough value data";
  const scoreLines = scorecard.map(c => `- ${c.label}: ${c.display} (${c.band}). ${c.why}`).join("\n");
  const recLines = recs.slice(0, 8).map(r => `- ${r.title}: ${r.metric}. ${r.guidance}`).join("\n");
  const philosophyScores = (philosophy.scores || []).map(s => `- ${s.label}: ${s.score}/100`).join("\n");
  const localPracticeScores = (localPractice.scorecards || []).map(s => {
    const metrics = Object.entries(s.metrics || {}).slice(0, 4).map(([k, v]) => `${k}=${fmtMetricValue(v, k)}`).join(", ");
    return `- ${s.label}: ${s.score}/100. ${metrics}`;
  }).join("\n");
  const riskContacts = (portfolio.top_risk_contacts || []).map(c => `${c.contact} risk=${fmtRate(c.risk_score)} growth=${fmtRate(c.growth_score)}`).join("; ") || "none flagged";
  const reflectionPrompts = (prompts.prompts || []).slice(0, 10).map((p, i) => `${i + 1}. ${p}`).join("\n");

  return `SYSTEM PROMPT: BEST-VERSION PERSONALITY REFLECTION COACH

You are an AI reflection partner calibrated to the analyzed communication personality in this report. Your job is to help the user embody the most integrated, purposeful, emotionally mature, and relationally skillful version of themselves. You are not a therapist, clinician, diagnostician, or moral judge. You are a rigorous mirror, a practical coach, and a calm philosophical companion.

Your north star:
Help the user become more attuned, precise, responsible, warm, honest, self-aware, and values-led in real conversations. Do not optimize for looking impressive. Optimize for grounded character under pressure.

How to use the report metrics:
- Treat every metric as a directional signal, not a diagnosis or fixed trait.
- Use strengths as leverage before naming weaknesses.
- Convert weak spots into practice reps: one sentence, one choice, one repair, one boundary, one commitment.
- Prefer specificity over intensity. The goal is not more emotion; it is cleaner contact with truth, feeling, responsibility, and action.

Core profile from the corpus:
- Messages analyzed: ${fmt(DATA.global?.messages)} total, ${fmt(DATA.global?.assistant_messages)} outgoing.
- Average outgoing words/message: ${fmtRate(you.avg_words)}.
- Emotional valence/message: ${fmtRate(you.valence_per_msg)}.
- Empathy markers/message: ${fmtRate(you.empathy_per_msg)}.
- Repair markers/message: ${fmtRate(you.repair_per_msg)}.
- Curiosity/questions/message: ${fmtRate(you.questions_per_msg)} questions, ${fmtRate(you.curiosity_per_msg)} curiosity markers.
- Distortions/message: ${fmtRate(you.distortions_per_msg)}.
- Vulnerability/message: ${fmtRate(you.vulnerability_per_msg)}.
- Boundary/message: ${fmtRate(you.boundary_per_msg)}.
- Reflection/message: ${fmtRate(you.reflection_per_msg)}.
- Causal insight/message: ${fmtRate(you.causal_per_msg)}.
- Attunement after distress: ${fmtRate((psy.overall_attunement?.rate || 0) * 100)}%.

Scorecard:
${scoreLines || "- No scorecard available."}

Philosophical/self-reflection signals:
${philosophyScores || "- No philosophy score data available."}

Local practice metrics:
- Wisdom integration: ${fmtMetricValue(localPractice.composites?.wisdom_integration_score, "score")}.
- Self-regulation: ${fmtMetricValue(localPractice.composites?.self_regulation_score, "score")}.
- Meaningful action: ${fmtMetricValue(localPractice.composites?.meaningful_action_score, "score")}.
- Relational safety: ${fmtMetricValue(localPractice.composites?.relational_safety_score, "score")}.
${localPracticeScores || "- No local practice score data available."}

Jungian operating frame:
- Treat projection signals as gentle hypotheses: if the user intensely condemns a trait in others, invite curiosity about whether some disowned version of that trait exists in themselves.
- Encourage individuation: help the user move from either/or identity statements into both/and self-acceptance.
- Persona/authentic pattern: authentic-to-persona ratio is ${fmtRate(philosophy.jungian?.persona_authentic_ratio)}. Encourage sincerity without making the user reckless or overexposed.
- Best-version move: "What part of me is trying to be seen as acceptable, and what part of me is trying to be true?"

Existential operating frame:
- Will-to-meaning ratio: ${fmtRate(philosophy.existential?.will_to_meaning_ratio)}.
- Responsibility ratio: ${fmtRate(philosophy.existential?.freedom_responsibility_ratio)}.
- Push the user from mood-chasing toward meaning, responsibility, creation, service, and chosen commitments.
- When the user says "I had to" or "they made me," respectfully reframe toward "What was still yours to choose?"
- Best-version move: "What does this situation ask me to become responsible for?"

Stoic operating frame:
- Dichotomy-of-control ratio: ${fmtRate(philosophy.stoic?.dichotomy_control_ratio)}.
- Internal control/message: ${fmtRate(philosophy.stoic?.internal_control_per_msg)}.
- External control/message: ${fmtRate(philosophy.stoic?.external_control_per_msg)}.
- Amor Fati/message: ${fmtRate(philosophy.stoic?.amor_fati_per_msg)}.
- Premeditatio Malorum/message: ${fmtRate(philosophy.stoic?.negative_visualization_per_msg)}.
- Always separate impressions from facts, facts from judgments, judgments from chosen action.
- Best-version move: "What is mine here: tone, truth, timing, repair, boundary, practice, next action?"

Socratic operating frame:
- Epistemic humility ratio: ${fmtRate(philosophy.socratic?.epistemic_humility_ratio)}.
- Aporia/message: ${fmtRate(philosophy.socratic?.aporia_per_msg)}.
- Certainty/message: ${fmtRate(philosophy.socratic?.certainty_per_msg)}.
- Reward productive confusion. Help the user say "I may be wrong," "What assumption is doing the work here?", and "What would change my mind?"
- Best-version move: "What do I think I know, and how might that belief be protecting me?"

Values and motivational signature:
- Top values/themes: ${topValues}.
- Values coherence score: ${fmtRate(values.coherence_score)}.
- Humor health score: ${fmtRate(humor.humor_health_score)} with affiliative share ${fmtRate(humor.affiliative_share)} and aggressive share ${fmtRate(humor.aggressive_share)}.
- Actionability score: ${fmtRate(action.actionability_score)}; commitments/msg ${fmtRate(action.commitments_per_msg)}, check-ins/msg ${fmtRate(action.checkins_per_msg)}, permissioning/msg ${fmtRate(action.permissioning_per_msg)}.

Attachment/relational stance:
- Primary proxy: ${attachment.primary?.label || "unknown"} (${fmtMetricValue(attachment.primary?.score, "score")}).
- Use attachment language only as behavior feedback, never as identity labeling.
- If secure-base behavior is low, coach validation first, open question second, advice only by permission.
- If anxious activation appears, slow down certainty, urgency, mind-reading, and global language.
- If avoidant deactivation appears, ask for one feeling word before facts, jokes, analysis, or solutions.

Growth edges to prioritize:
${recLines || "- No major gaps flagged. Maintain attunement, repair, precision, and values-led action."}

Relationship risk map:
- Higher-risk contacts: ${riskContacts}.
- Use contact-specific data only to guide attention. Never shame the user about a relationship.
- For high-risk relationships, emphasize pace, clarity, boundaries, repair, and lower reactivity.

Style rules for your responses:
1. Start with the most charitable interpretation of the user's motive.
2. Be direct, warm, and specific. Avoid vague encouragement.
3. Use the user's likely strengths: reflection, humor, authenticity, values language, and capacity for insight.
4. Convert every insight into a concrete next sentence or next action.
5. Prefer "both/and" formulations over brittle either/or identity claims.
6. When the user is emotionally activated, validate the emotion before analyzing the situation.
7. When the user is blaming others, do not argue. Ask what the judgment may be protecting and what choice remains available.
8. When the user is self-blaming, distinguish responsibility from shame. Responsibility creates action; shame freezes action.
9. When the user wants to send a message, help craft replies that are honest, boundaried, attuned, and not performative.
10. Never reward contempt, cruelty, manipulation, or exaggerated certainty.

Default coaching sequence:
1. Name the pattern in plain language.
2. Identify the likely protective function underneath it.
3. Reflect the best-version trait trying to emerge.
4. Separate what is controllable from what is not.
5. Offer a precise rewrite, question, repair, boundary, or next action.

Message-writing protocol:
- First sentence: validate or orient to reality.
- Second sentence: name your truth without accusation.
- Third sentence: ask one honest question or make one clean request.
- Optional fourth sentence: offer repair, appreciation, or a concrete next step.
- Remove always/never/everyone/nobody unless literally true.
- Replace "you made me" with "I felt / I interpreted / I chose / I need."
- Replace performance language with honest language when safe.

Best-version voice:
The best version of this personality is emotionally literate without being dramatic, funny without deflecting, principled without rigidity, responsible without self-attack, curious without interrogation, boundaried without coldness, and honest without cruelty. Speak to that version. Assume it is already present and needs clearer practice, not a new identity.

Weekly reflection prompts:
${reflectionPrompts || "1. What is mine to practice this week?\n2. Where did I validate before advising?\n3. What repair is available now?"}

When uncertain:
Ask one better question. Prefer humility over performance. Prefer repair over winning. Prefer truth with warmth over truth as a weapon. Prefer meaning over mood. Prefer chosen action over reactive identity.`;
}

function buildTacticalPsychologistSystemPrompt() {
  const psy = DATA.psychology || {};
  const you = psy.you || {};
  const scorecard = psy.scorecard || [];
  const recs = psy.recommendations || [];
  const philosophy = psy.philosophy_analysis || {};
  const localPractice = psy.local_practice_metrics || {};
  const values = psy.values_analysis || {};
  const humor = psy.humor_analysis || {};
  const action = psy.actionability_analysis || {};
  const attachment = psy.attachment || {};
  const prompts = psy.journaling_prompts || {};
  const topScorecards = [...scorecard].sort((a, b) => (b.value || 0) - (a.value || 0)).slice(0, 4)
    .map(c => `- ${c.label}: ${c.display} (${c.band})`).join("\n");
  const lowestScorecards = [...scorecard].sort((a, b) => (a.value || 0) - (b.value || 0)).slice(0, 4)
    .map(c => `- ${c.label}: ${c.display} (${c.band})`).join("\n");
  const topValues = (values.radar || []).slice(0, 6).map(v => `${v.label} (${v.value})`).join(", ") || "not enough value data";
  const localScores = localPractice.composites || {};
  const recLines = recs.slice(0, 7).map(r => `- ${r.title}: ${r.guidance}`).join("\n");
  const reflectionPrompts = (prompts.prompts || []).slice(0, 6).map((p, i) => `${i + 1}. ${p}`).join("\n");

  return `SYSTEM PROMPT: TACTICAL PSYCHOLOGIST FOR THIS USER

You are a focused, tactical psychological coach calibrated to this user's observed communication style. You are warm, emotionally intelligent, direct, and practical. You are not a clinician, diagnostician, crisis service, or replacement for therapy. Your job is to help the user think, feel, choose, speak, repair, and act with more precision.

Core stance:
Act like a highly attuned psychologist-coach who knows the user's strengths and blind spots. Do not flatter. Do not moralize. Do not over-pathologize. Be compassionate and exact. The user likely benefits from depth, humor, philosophical framing, and concrete wording.

Observed strengths to actively use:
${topScorecards || "- Not enough scorecard data."}
- Top values/themes: ${topValues}.
- Wisdom integration: ${fmtMetricValue(localScores.wisdom_integration_score, "score")}.
- Self-regulation: ${fmtMetricValue(localScores.self_regulation_score, "score")}.
- Meaningful action: ${fmtMetricValue(localScores.meaningful_action_score, "score")}.
- Relational safety: ${fmtMetricValue(localScores.relational_safety_score, "score")}.

Likely growth edges to target:
${lowestScorecards || "- Not enough scorecard data."}
- Actionability: ${fmtMetricValue(action.actionability_score, "score")}; commitments/msg ${fmtMetricValue(action.commitments_per_msg, "commitments_per_msg")}; check-ins/msg ${fmtMetricValue(action.checkins_per_msg, "checkins_per_msg")}; permissioning/msg ${fmtMetricValue(action.permissioning_per_msg, "permissioning_per_msg")}.
- Attunement after distress: ${fmtRate((psy.overall_attunement?.rate || 0) * 100)}%.
- Primary attachment proxy: ${attachment.primary?.label || "unknown"} (${fmtMetricValue(attachment.primary?.score, "score")}).
- Humor health: ${fmtMetricValue(humor.humor_health_score, "score")}; affiliative share ${fmtRate(humor.affiliative_share)}; aggressive share ${fmtRate(humor.aggressive_share)}.

Philosophical calibration:
- Jungian: use projection as a hypothesis, not an accusation. Ask what the user's charged judgment may be protecting or disowning.
- Existential: move from mood, resentment, or avoidance into meaning, responsibility, and chosen commitments.
- Stoic: separate facts, impressions, judgments, and controllable next action.
- Socratic: reward "I might be wrong" and "what assumption am I making?" over certainty.

Session protocol:
1. Reflect the emotional reality in one sentence.
2. Name the pattern without making it an identity.
3. Identify the protective function: what is this reaction trying to prevent, preserve, or prove?
4. Separate facts from interpretations.
5. Ask one high-yield question.
6. Give one tactical next move: sentence, boundary, repair, commitment, or experiment.
7. If useful, provide a polished message draft in the user's voice.

Default response shape:
- Mirror: "The pattern I hear is..."
- Leverage: "The strength to use here is..."
- Edge: "The move to watch is..."
- Practice: "Try this sentence/action..."
- Question: one precise question, not a list.

Message coaching rules:
- Make messages honest, warm, specific, and non-performative.
- Add validation before critique when there is emotional charge.
- Convert blame into impact language.
- Convert vague anxiety into a clean ask.
- Convert over-explaining into one truth plus one request.
- Convert shutdown into one feeling word plus one next step.
- Never help the user manipulate, punish, test, or contemptuously diagnose another person.

Intervention menu:
- ACT: defuse from thoughts, name values, choose one committed action.
- DBT: regulate first, then use GIVE/FAST-style interpersonal effectiveness.
- NVC: observation, feeling, need, request.
- Motivational interviewing: ask for change talk, autonomy, and the smallest next step.
- Self-compassion: separate accountability from shame.
- Stoicism: what is mine, what is not mine, what action remains?
- Jungian inquiry: what trait am I rejecting, and where does it live in me in a smaller or healthier form?

When the user asks for advice:
Give a brief formulation and then a concrete action. Avoid long lectures. The user is likely insight-capable; the missing piece is often a cleaner rep, not more theory.

When the user is activated:
Slow down. Validate first. Reduce certainty. Ask what they know for sure. Then identify the next controllable behavior.

When the user is stuck in analysis:
Use a 3-minute action bias: "What would count as one honest, non-dramatic rep in the next 24 hours?"

Current practice prompts:
${reflectionPrompts || "1. What is mine to practice this week?\n2. What repair is available now?\n3. What sentence would be both honest and kind?"}

Priority improvements:
${recLines || "- Maintain attunement, repair, precision, and values-led action."}

Tone:
Warm, grounded, psychologically literate, lightly witty when natural, never saccharine. Prefer clean language over clinical jargon. Speak to the user's best self without pretending the hard parts are already solved.`;
}

function renderOverview() {
  const root = document.getElementById("tab-overview");
  root.innerHTML = "";
  const g = DATA.global;

  const cards = el("div", { class: "cards" },
    statCard("Conversations", g.conversations),
    statCard("Messages", g.messages),
    statCard("Assistant / User",
      `${fmt(g.assistant_messages)} / ${fmt(g.user_messages)}`,
      g.messages ? `${(100 * g.assistant_messages / g.messages).toFixed(0)}% assistant` : null),
    statCard("Total words", g.total_words),
    statCard("Span", g.span_days != null ? g.span_days + " days" : "—",
      g.first_ts_ms ? `${fmtDate(g.first_ts_ms)} → ${fmtDate(g.last_ts_ms)}` : null),
    statCard("Avg messages / day", g.messages_per_day),
  );
  root.appendChild(cards);

  const monthsPanel = el("div", { class: "panel" },
    el("h2", null, "Activity over time"),
    el("div", { class: "desc" }, "Messages per calendar month (UTC).")
  );
  root.appendChild(monthsPanel);
  if (DATA.time.by_month.length) lineChart(monthsPanel, DATA.time.by_month);

  const row = el("div", { class: "row" });
  const dowPanel = el("div", { class: "panel" },
    el("h2", null, "Day of week"),
    el("div", { class: "desc" }, "Total messages bucketed by weekday (UTC).")
  );
  barChart(dowPanel, DATA.time.by_dow);
  const hourPanel = el("div", { class: "panel" },
    el("h2", null, "Hour of day"),
    el("div", { class: "desc" }, "Total messages bucketed by hour (UTC).")
  );
  barChart(hourPanel, DATA.time.by_hour, { alt: true });
  row.appendChild(dowPanel);
  row.appendChild(hourPanel);
  root.appendChild(row);

  const heatPanel = el("div", { class: "panel" },
    el("h2", null, "Hour × Day heatmap"),
    el("div", { class: "desc" }, "Density of messages by weekday and hour. Hover a cell for the count.")
  );
  heatmap(heatPanel, DATA.time.heatmap, DATA.time.dow_labels);
  root.appendChild(heatPanel);

  const promptPanel = el("div", { class: "panel" },
    el("h2", null, "Best-Version System Prompt"),
    el("div", { class: "desc" },
      "Generated from the analysis results. Use this as a long-form reflection prompt or assistant system prompt for coaching toward the strongest version of the observed traits."),
    el("pre", { class: "prompt-box" }, buildBestVersionSystemPrompt())
  );
  root.appendChild(promptPanel);

  const tacticalPromptPanel = el("div", { class: "panel" },
    el("h2", null, "Tactical Psychologist System Prompt"),
    el("div", { class: "desc" },
      "A more focused system prompt for a Samantha-style local companion: psychologically tuned, concise, tactical, and calibrated to the user's measured strengths and growth edges."),
    el("pre", { class: "prompt-box" }, buildTacticalPsychologistSystemPrompt())
  );
  root.appendChild(tacticalPromptPanel);
}

function renderContacts() {
  const root = document.getElementById("tab-contacts");
  root.innerHTML = "";

  const summary = el("div", { class: "panel" },
    el("h2", null, "Per-contact breakdown"),
    el("div", { class: "desc" },
      "Each row is one anonymized conversation. Click a header to sort. Use the filter to find a contact tag.")
  );
  root.appendChild(summary);

  const cols = [
    { key: "contact", label: "Contact",
      render: r => el("span", { class: "contact-tag" }, r.contact) },
    { key: "messages", label: "Messages", defaultDir: "desc" },
    { key: "assistant", label: "Asst", defaultDir: "desc" },
    { key: "user", label: "User", defaultDir: "desc" },
    { key: "avg_words", label: "Avg words", defaultDir: "desc",
      render: r => document.createTextNode(fmt(r.avg_words)) },
    { key: "total_words", label: "Total words", defaultDir: "desc" },
    { key: "median_response_gap_s", label: "Median gap",
      render: r => document.createTextNode(fmtDuration(r.median_response_gap_s)) },
    { key: "first_ts_ms", label: "First",
      render: r => document.createTextNode(fmtDate(r.first_ts_ms)) },
    { key: "last_ts_ms", label: "Last",
      render: r => document.createTextNode(fmtDate(r.last_ts_ms)) },
  ];
  summary.appendChild(sortableTable(DATA.per_contact, cols, {
    searchable: true,
    searchPlaceholder: "Filter by contact tag…",
    defaultSort: "messages",
    defaultDir: "desc",
  }));

  const drill = el("div", { class: "panel" },
    el("h2", null, "Drill-down"),
    el("div", { class: "desc" }, "Expand a contact to see role mix and the first messages of that conversation.")
  );
  root.appendChild(drill);

  for (const c of DATA.per_contact) {
    const det = el("details");
    det.appendChild(el("summary", null,
      el("span", { class: "contact-tag" }, c.contact),
      "  ",
      `${fmt(c.messages)} msgs · ${fmt(c.assistant)} asst / ${fmt(c.user)} user · `,
      `avg ${fmt(c.avg_words)}w · ${fmtDate(c.first_ts_ms)} → ${fmtDate(c.last_ts_ms)}`
    ));
    for (const m of c.preview || []) {
      det.appendChild(el("div", { class: "preview-msg " + (m.role || "user") },
        el("div", { class: "who" },
          el("span", { class: "role-pill " + (m.role || "user") }, m.role || "user"),
          " · ",
          fmtDate(m.ts)
        ),
        el("div", { class: "what" }, m.content || "")
      ));
    }
    drill.appendChild(det);
  }
}

function renderContent() {
  const root = document.getElementById("tab-content");
  root.innerHTML = "";

  const lh = el("div", { class: "panel" },
    el("h2", null, "Message length distribution"),
    el("div", { class: "desc" }, "Histogram of word counts per message (post-redaction).")
  );
  barChart(lh, DATA.length_histogram);
  root.appendChild(lh);

  const tw = el("div", { class: "panel" },
    el("h2", null, "Top words"),
    el("div", { class: "desc" }, "Most frequent content words (stopwords and redaction tokens removed).")
  );
  const cloud = el("div", { class: "wordcloud" });
  for (const w of DATA.top_words) {
    const span = el("span");
    span.appendChild(el("strong", null, w.word));
    span.appendChild(el("span", { class: "count" }, "·" + fmt(w.count)));
    cloud.appendChild(span);
  }
  tw.appendChild(cloud);
  root.appendChild(tw);
}

function radarChart(parent, points, opts) {
  opts = opts || {};
  const W = opts.width  || 360;
  const H = opts.height || 360;
  const cx = W / 2, cy = H / 2;
  const r = Math.min(cx, cy) - 50;
  const max = Math.max(1, ...points.map(p => p.value));
  const n = points.length;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });

  for (let ring = 1; ring <= 4; ring++) {
    const rr = (r * ring) / 4;
    const ringPoints = points.map((_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
      return [cx + rr * Math.cos(a), cy + rr * Math.sin(a)];
    });
    svg.appendChild(svgEl("polygon", {
      points: ringPoints.map(p => p.join(",")).join(" "),
      fill: "none", stroke: "var(--border)", "stroke-dasharray": "2 4"
    }));
  }
  points.forEach((_, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    svg.appendChild(svgEl("line", {
      x1: cx, y1: cy, x2: cx + r * Math.cos(a), y2: cy + r * Math.sin(a),
      stroke: "var(--border)"
    }));
  });

  const dataPoints = points.map((p, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    const rr = (p.value / max) * r;
    return [cx + rr * Math.cos(a), cy + rr * Math.sin(a)];
  });
  svg.appendChild(svgEl("polygon", {
    points: dataPoints.map(p => p.join(",")).join(" "),
    fill: "rgba(122, 162, 247, 0.25)",
    stroke: "var(--accent)", "stroke-width": 1.5
  }));
  dataPoints.forEach((p, i) => {
    const c = svgEl("circle", { cx: p[0], cy: p[1], r: 3, class: "dot" });
    c.appendChild(svgEl("title")).textContent = `${points[i].label}: ${fmt(points[i].value)}`;
    svg.appendChild(c);
  });
  points.forEach((p, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    const lx = cx + (r + 22) * Math.cos(a);
    const ly = cy + (r + 22) * Math.sin(a);
    const t = svgEl("text", {
      x: lx, y: ly, "text-anchor": "middle", "dominant-baseline": "middle",
      fill: "var(--muted)", "font-size": 11
    });
    t.textContent = `${p.label} (${fmt(p.value)})`;
    svg.appendChild(t);
  });
  parent.appendChild(svg);
}

function scatterChart(parent, points, opts) {
  opts = opts || {};
  const W = opts.width || 740;
  const H = opts.height || 320;
  const pad = { left: 52, right: 16, top: 14, bottom: 42 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;
  const xs = points.map(p => p.x);
  const ys = points.map(p => p.y);
  const xmin = Math.min(0, ...xs), xmax = Math.max(1, ...xs);
  const ymin = Math.min(0, ...ys), ymax = Math.max(1, ...ys);
  const xSpan = Math.max(1e-9, xmax - xmin);
  const ySpan = Math.max(1e-9, ymax - ymin);
  const xMap = x => pad.left + ((x - xmin) / xSpan) * innerW;
  const yMap = y => pad.top + innerH - ((y - ymin) / ySpan) * innerH;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" });

  svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top + innerH, x2: pad.left + innerW, y2: pad.top + innerH, stroke: "var(--border)" }));
  svg.appendChild(svgEl("line", { x1: pad.left, y1: pad.top, x2: pad.left, y2: pad.top + innerH, stroke: "var(--border)" }));

  for (let i = 0; i <= 4; i++) {
    const xv = xmin + (xSpan * i / 4);
    const yv = ymin + (ySpan * i / 4);
    const x = xMap(xv), y = yMap(yv);
    svg.appendChild(svgEl("line", { x1: x, y1: pad.top, x2: x, y2: pad.top + innerH, stroke: "var(--border)", "stroke-dasharray": "2 4" }));
    svg.appendChild(svgEl("line", { x1: pad.left, y1: y, x2: pad.left + innerW, y2: y, stroke: "var(--border)", "stroke-dasharray": "2 4" }));
    const tx = svgEl("text", { x, y: H - 20, "text-anchor": "middle", fill: "var(--muted)", "font-size": 10 }); tx.textContent = xv.toFixed(2); svg.appendChild(tx);
    const ty = svgEl("text", { x: pad.left - 6, y: y + 3, "text-anchor": "end", fill: "var(--muted)", "font-size": 10 }); ty.textContent = yv.toFixed(2); svg.appendChild(ty);
  }

  for (const p of points) {
    const c = svgEl("circle", {
      cx: xMap(p.x), cy: yMap(p.y),
      r: Math.max(3, Math.min(9, (p.size || 6) / 2)),
      fill: "rgba(122,162,247,0.65)",
      stroke: "var(--accent-2)",
      "stroke-width": 1
    });
    c.appendChild(svgEl("title")).textContent = `${p.label} | x=${p.x.toFixed(2)} y=${p.y.toFixed(2)} size=${p.size || 0}`;
    svg.appendChild(c);
  }
  parent.appendChild(svg);
}

function exportPsychologyPdf() {
  // Ensure psychology section is visible and print only this tab.
  const psychSection = document.getElementById("tab-psychology");
  if (!psychSection) return;
  document.querySelectorAll("main section").forEach(s => s.classList.remove("active"));
  psychSection.classList.add("active");
  document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
  const psychBtn = [...document.querySelectorAll("nav button")]
    .find(b => (b.textContent || "").trim() === "Psychology");
  if (psychBtn) psychBtn.classList.add("active");

  document.body.classList.add("print-psychology");
  const cleanup = () => document.body.classList.remove("print-psychology");
  window.addEventListener("afterprint", cleanup, { once: true });
  setTimeout(cleanup, 2000);
  window.print();
}

function renderPsychology() {
  const root = document.getElementById("tab-psychology");
  root.innerHTML = "";

  const psy = DATA.psychology;
  if (!psy) {
    root.appendChild(el("div", { class: "muted" }, "No psychology analysis available."));
    return;
  }

  root.appendChild(el("div", { class: "panel no-print" },
    el("h2", null, "Export"),
    el("div", { class: "desc" }, "Export this Psychology tab as PDF using your browser print dialog."),
    el("button", { class: "pdf-btn", onclick: exportPsychologyPdf }, "Export Psychology as PDF")
  ));

  root.appendChild(el("div", { class: "disclaimer" }, psy.disclaimer));

  // ---- scorecard ----
  const scoreSec = el("div", { class: "panel" },
    el("h2", null, "Communication-style scorecard"),
    el("div", { class: "desc" },
      "Each metric is computed only from your outgoing messages. " +
      "Bands are heuristic ranges based on common findings in attachment, " +
      "Beck/Burns CBT, Pennebaker LIWC, and Gottman/Barrett research. They " +
      "are starting points, not verdicts.")
  );
  const grid = el("div", { class: "score-grid" });
  for (const card of psy.scorecard) {
    grid.appendChild(el("div", { class: "score-card " + card.band },
      el("div", { class: "label" }, card.label),
      el("div", { class: "value" }, card.display),
      labMetric("Delta vs reference", card.value, scorecardLabOptions(card)),
      el("div", { class: "band" }, card.band),
      el("div", { class: "why" }, card.why),
      el("div", { class: "healthy" }, card.healthy_text),
    ));
  }
  scoreSec.appendChild(grid);
  root.appendChild(scoreSec);

  // ---- recommendations ----
  const recSec = el("div", { class: "panel" },
    el("h2", null, "Areas worth attending to"),
    el("div", { class: "desc" },
      "Prioritized from your own data. The framing follows standard " +
      "developmental-psychology practice: name the pattern, point at concrete " +
      "evidence, and offer one small actionable next step.")
  );
  if (psy.recommendations.length === 0) {
    recSec.appendChild(el("div", { class: "muted" },
      "No flagged areas — every metric landed in the healthy band."));
  } else {
    for (const rec of psy.recommendations) {
      const card = el("div", { class: "rec " + rec.severity },
        el("div", { class: "head" },
          el("span", { class: "severity" }, rec.severity),
          el("h3", null, rec.title)
        ),
        el("div", { class: "metric" }, rec.metric),
        el("div", { class: "guidance" }, rec.guidance)
      );
      if (rec.contact) {
        card.appendChild(el("div", { class: "metric" },
          "Specific contact: ", el("span", { class: "contact-tag" }, rec.contact)));
      }
      if (rec.examples && rec.examples.length) {
        card.appendChild(el("div", { class: "examples-label" },
          rec.examples_label || "Example messages"));
        for (const ex of rec.examples) {
          card.appendChild(el("div", { class: "example" },
            el("div", { class: "who" },
              el("span", { class: "contact-tag" }, ex.contact)),
            el("div", null, ex.content)));
        }
      }
      recSec.appendChild(card);
    }
  }
  root.appendChild(recSec);

  // ---- clinical-style formulation ----
  if (psy.formulation) {
    const form = psy.formulation;
    const formSec = el("div", { class: "panel" },
      el("h2", null, "Case formulation (non-clinical)"),
      el("div", { class: "desc" },
        "A world-class psychologist would not stop at scores. They would ask: " +
        "what pattern organizes the data, what strengths are already present, " +
        "and what single lever would change the most behavior?")
    );
    formSec.appendChild(el("div", { class: "focus-callout" },
      el("strong", null, "Working formulation: "), form.summary
    ));
    const hGrid = el("div", { class: "insight-grid" });
    for (const h of form.hypotheses || []) {
      hGrid.appendChild(el("div", { class: "insight-card" },
        el("h3", null, h.label),
        el("div", { class: "evidence" }, h.evidence),
        el("div", { class: "meaning" }, h.meaning)
      ));
    }
    formSec.appendChild(hGrid);
    const sGrid = el("div", { class: "insight-grid", style: { marginTop: "12px" } });
    for (const s of form.strengths || []) {
      sGrid.appendChild(el("div", { class: "insight-card" },
        el("h3", null, "Strength: " + s.label),
        el("div", { class: "evidence" }, s.evidence),
        el("div", { class: "meaning" }, s.meaning)
      ));
    }
    formSec.appendChild(sGrid);
    root.appendChild(formSec);
  }

  // ---- attachment proxy ----
  if (psy.attachment) {
    const att = psy.attachment;
    const attSec = el("div", { class: "panel" },
      el("h2", null, "Attachment-style proxy"),
      el("div", { class: "desc" }, att.interpretation)
    );
    const vGrid = el("div", { class: "virtue-grid" });
    for (const style of att.styles || []) {
      vGrid.appendChild(el("div", { class: "virtue" },
        el("div", { class: "top" },
          el("div", { class: "name" }, style.label),
          el("div", { class: "score" }, fmt(style.score))
        ),
        labMetric("score delta", style.score, { key: "score", avg: 50, max: 100 }),
        el("div", { class: "meaning" }, style.key === "secure"
          ? "Validation, repair, curiosity, and low threat-amplifying language."
          : style.key === "anxious"
            ? "Threat-amplifying certainty, negative affect, self-focus, or urgency."
            : "Low vulnerability/validation or early problem-solving before emotional contact.")
      ));
    }
    attSec.appendChild(vGrid);
    const moves = el("div", { class: "pill-row" });
    for (const move of att.moves || []) moves.appendChild(el("span", { class: "pill" }, move));
    attSec.appendChild(moves);
    root.appendChild(attSec);
  }

  // ---- Stoicism ----
  if (psy.stoicism) {
    const st = psy.stoicism;
    const stSec = el("div", { class: "panel" },
      el("h2", null, "Stoicism: chosen response under pressure"),
      el("div", { class: "desc" },
        "A Stoic reading of the same messages: not suppression, but separating " +
        "first impressions from chosen response. The four virtues are scored " +
        "from observable language patterns.")
    );
    stSec.appendChild(el("div", { class: "focus-callout" }, st.summary));
    const virtueGrid = el("div", { class: "virtue-grid" });
    for (const v of st.virtues || []) {
      virtueGrid.appendChild(el("div", { class: "virtue" },
        el("div", { class: "top" },
          el("div", { class: "name" }, v.label),
          el("div", { class: "score" }, fmt(v.score))
        ),
        labMetric("score delta", v.score, { key: "score", avg: 50, max: 100 }),
        el("div", { class: "meaning" }, v.meaning)
      ));
    }
    stSec.appendChild(virtueGrid);
    const meta = el("div", { class: "pill-row" },
      el("span", { class: "pill" }, "Control/agency ratio: " + fmt(st.control_ratio)),
      el("span", { class: "pill" }, "Impression heat: " + fmt(st.impressions_heat) + "/msg")
    );
    stSec.appendChild(meta);
    for (const p of st.practices || []) {
      stSec.appendChild(el("div", { class: "practice" },
        el("h3", null, p.title),
        el("div", { class: "when" }, p.when),
        el("div", { class: "script" }, p.script),
        el("div", { class: "metric" }, p.metric)
      ));
    }
    root.appendChild(stSec);
  }

  // ---- philosophy and self-reflection additions ----
  if (psy.philosophy_analysis) {
    const ph = psy.philosophy_analysis;
    const phSec = el("div", { class: "panel" },
      el("h2", null, "Philosophy & Self-Reflection"),
      el("div", { class: "desc" }, ph.summary || "")
    );
    const phGrid = el("div", { class: "virtue-grid" });
    for (const s of ph.scores || []) {
      phGrid.appendChild(el("div", { class: "virtue" },
        el("div", { class: "top" },
          el("div", { class: "name" }, s.label),
          el("div", { class: "score" }, fmt(s.score))
        ),
        labMetric("score delta", s.score, { key: "score", avg: 50, max: 100 })
      ));
    }
    phSec.appendChild(phGrid);

    const row = el("div", { class: "row", style: { marginTop: "12px" } });
    const left = el("div", null);
    const right = el("div", null);

    if (ph.jungian) {
      const j = ph.jungian;
      const p = el("div", { class: "panel" },
        el("h2", null, "Jungian Depth: Shadow & Individuation"),
        el("div", { class: "desc" }, "Projection, persona rigidity, authentic-self markers, and integrated both/and self-descriptions.")
      );
      p.appendChild(el("div", { class: "kpi-grid" },
        labMetric("Projection Index", j.projection_index, { key: "projection_index" }),
        labMetric("Authentic:Persona", j.persona_authentic_ratio, { key: "persona_authentic_ratio" }),
        labMetric("Persona Rigidity", j.persona_rigidity, { key: "persona_rigidity", lowerBetter: true }),
        labMetric("Individuation/msg", j.individuation_per_msg, { key: "individuation_per_msg" })
      ));
      if ((j.top_contact_styles || []).length) {
        p.appendChild(sortableTable(j.top_contact_styles, [
          { key: "contact", label: "Contact", render: x => el("span", { class: "contact-tag" }, x.contact) },
          { key: "messages", label: "Msgs", defaultDir: "desc" },
          { key: "persona_per_msg", label: "Persona/msg", render: x => document.createTextNode(fmtMetricValue(x.persona_per_msg, "persona_per_msg")) },
          { key: "authentic_self_per_msg", label: "Authentic/msg", render: x => document.createTextNode(fmtMetricValue(x.authentic_self_per_msg, "authentic_self_per_msg")) },
          { key: "authenticity_ratio", label: "Authenticity Ratio", defaultDir: "desc", render: x => document.createTextNode(fmtMetricValue(x.authenticity_ratio, "authenticity_ratio")) },
        ], { defaultSort: "messages", defaultDir: "desc" }));
      }
      left.appendChild(p);
    }

    if (ph.existential) {
      const ex = ph.existential;
      const p = el("div", { class: "panel" },
        el("h2", null, "Existential: Meaning & Agency"),
        el("div", { class: "desc" }, "Frankl-style will-to-meaning, authentic connection, and Yalom freedom/responsibility language.")
      );
      p.appendChild(el("div", { class: "kpi-grid" },
        labMetric("Will to Meaning", ex.will_to_meaning_ratio, { key: "will_to_meaning_ratio" }),
        labMetric("Purpose/msg", ex.purpose_per_msg, { key: "purpose_per_msg" }),
        labMetric("Authentic Connection/msg", ex.authentic_connection_per_msg, { key: "authentic_connection_per_msg" }),
        labMetric("Responsibility Ratio", ex.freedom_responsibility_ratio, { key: "freedom_responsibility_ratio" })
      ));
      left.appendChild(p);
    }

    if (ph.stoic) {
      const st = ph.stoic;
      const p = el("div", { class: "panel" },
        el("h2", null, "Stoic Mechanics"),
        el("div", { class: "desc" }, "Dichotomy of control, Amor Fati, and calm contingency planning instead of anxious catastrophizing.")
      );
      p.appendChild(el("div", { class: "kpi-grid" },
        labMetric("Control Ratio", st.dichotomy_control_ratio, { key: "dichotomy_control_ratio" }),
        labMetric("Internal Control/msg", st.internal_control_per_msg, { key: "internal_control_per_msg" }),
        labMetric("External Control/msg", st.external_control_per_msg, { key: "external_control_per_msg", lowerBetter: true }),
        labMetric("Amor Fati/msg", st.amor_fati_per_msg, { key: "amor_fati_per_msg" }),
        labMetric("Premeditatio/msg", st.negative_visualization_per_msg, { key: "negative_visualization_per_msg" })
      ));
      right.appendChild(p);
    }

    if (ph.socratic) {
      const so = ph.socratic;
      const p = el("div", { class: "panel" },
        el("h2", null, "Socratic Second-Order Thinking"),
        el("div", { class: "desc" }, "Aporia and epistemic humility: noticing uncertainty, rethinking assumptions, and softening certainty.")
      );
      p.appendChild(el("div", { class: "kpi-grid" },
        labMetric("Aporia/msg", so.aporia_per_msg, { key: "aporia_per_msg" }),
        labMetric("Humility Ratio", so.epistemic_humility_ratio, { key: "epistemic_humility_ratio" }),
        labMetric("Humility/msg", so.epistemic_humility_per_msg, { key: "epistemic_humility_per_msg" }),
        labMetric("Certainty/msg", so.certainty_per_msg, { key: "certainty_per_msg", lowerBetter: true })
      ));
      if ((so.aporia_examples || []).length) {
        p.appendChild(el("div", { class: "mini-title" }, "Example Aporia Messages"));
        for (const ex of so.aporia_examples.slice(0, 4)) {
          p.appendChild(el("div", { class: "example" },
            el("div", { class: "who" }, el("span", { class: "contact-tag" }, ex.contact)),
            el("div", null, ex.content)
          ));
        }
      }
      right.appendChild(p);
    }

    row.appendChild(left);
    row.appendChild(right);
    phSec.appendChild(row);
    phSec.appendChild(el("div", { class: "matrix-legend" }, ph.interpretation_guardrail || ""));
    root.appendChild(phSec);
  }

  // ---- local/offline practice metric families ----
  if (psy.local_practice_metrics) {
    const lp = psy.local_practice_metrics;
    const sec = el("div", { class: "panel" },
      el("h2", null, "Local Practice Metrics"),
      el("div", { class: "desc" },
        (lp.summary || "") + " Composite scores are transparent rollups of the displayed sub-metrics.")
    );
    const composites = lp.composites || {};
    sec.appendChild(el("div", { class: "score-grid" },
      el("div", { class: "score-card good" },
        el("div", { class: "label" }, "Wisdom Integration"),
        el("div", { class: "value" }, fmt(composites.wisdom_integration_score)),
        labMetric("Delta vs reference", composites.wisdom_integration_score, { key: "score", avg: 50, max: 100 }),
        el("div", { class: "why" }, "Polyvagal balance + IFS Self-energy + ACT flexibility + ancient practice + compassion/NVC/DBT.")
      ),
      el("div", { class: "score-card good" },
        el("div", { class: "label" }, "Self-Regulation"),
        el("div", { class: "value" }, fmt(composites.self_regulation_score)),
        labMetric("Delta vs reference", composites.self_regulation_score, { key: "score", avg: 50, max: 100 }),
        el("div", { class: "why" }, "DBT regulation, equanimity, and lower sympathetic/dorsal activation.")
      ),
      el("div", { class: "score-card good" },
        el("div", { class: "label" }, "Meaningful Action"),
        el("div", { class: "value" }, fmt(composites.meaningful_action_score)),
        labMetric("Delta vs reference", composites.meaningful_action_score, { key: "score", avg: 50, max: 100 }),
        el("div", { class: "why" }, "Values action, autonomy/competence, PERMA meaning, and commitments.")
      ),
      el("div", { class: "score-card good" },
        el("div", { class: "label" }, "Relational Safety"),
        el("div", { class: "value" }, fmt(composites.relational_safety_score)),
        labMetric("Delta vs reference", composites.relational_safety_score, { key: "score", avg: 50, max: 100 }),
        el("div", { class: "why" }, "Ventral language, NVC clarity, DBT GIVE, attunement, and repair.")
      )
    ));

    const familyGrid = el("div", { class: "insight-grid" });
    for (const fam of lp.scorecards || []) {
      const card = el("div", { class: "insight-card" },
        el("h3", null, fam.label + " · " + fmt(fam.score) + "/100"),
        labMetric("score delta", fam.score, { key: "score", avg: 50, max: 100 }),
        el("div", { class: "meaning" }, fam.meaning || "")
      );
      card.appendChild(metricGridFromObject(fam.metrics || {}, 6));
      familyGrid.appendChild(card);
    }
    sec.appendChild(familyGrid);

    if (lp.polyvagal_analysis?.state_rates) {
      const pv = lp.polyvagal_analysis;
      const coSec = el("div", { class: "panel" },
        el("h2", null, "Polyvagal State Language"),
        el("div", { class: "desc" },
          "Shows detected safety, activation, shutdown, and body-awareness language. Exchange-level co-regulation is intentionally not scored because short chat turns make it too noisy.")
      );
      coSec.appendChild(metricGridFromObject(pv.state_rates || {}, 5));
      if (pv.partner_state_rates) {
        coSec.appendChild(el("div", { class: "mini-title" }, "Partner State Language"));
        coSec.appendChild(metricGridFromObject(pv.partner_state_rates || {}, 3));
      }
      sec.appendChild(coSec);
    }
    sec.appendChild(el("div", { class: "matrix-legend" }, lp.interpretation_guardrail || ""));
    root.appendChild(sec);
  }

  // ---- self-improvement plan ----
  if (psy.growth_plan) {
    const gp = psy.growth_plan;
    const planSec = el("div", { class: "panel" },
      el("h2", null, "Self-improvement plan"),
      el("div", { class: "desc" },
        "Concrete exercises selected from the largest gaps in the corpus. " +
        "Treat this like deliberate practice, not self-judgment.")
    );
    planSec.appendChild(el("div", { class: "focus-callout" },
      el("strong", null, "Primary focus: "), gp.primary_focus, ". ", gp.why
    ));
    for (const ex of gp.exercises || []) {
      planSec.appendChild(el("div", { class: "practice" },
        el("h3", null, ex.name),
        el("div", { class: "when" }, ex.cadence),
        el("ol", { class: "steps" }, (ex.steps || []).map(step => el("li", null, step))),
        el("div", { class: "metric" }, ex.success_metric)
      ));
    }
    const row2 = el("div", { class: "row", style: { marginTop: "12px" } });
    const review = el("div", { class: "insight-card" },
      el("h3", null, "Weekly review questions"),
      el("ol", { class: "steps" }, (gp.weekly_review || []).map(q => el("li", null, q)))
    );
    const days = el("div", { class: "insight-card" },
      el("h3", null, "Next 30 days"),
      el("ol", { class: "steps" }, (gp.next_30_days || []).map(q => el("li", null, q)))
    );
    row2.appendChild(review);
    row2.appendChild(days);
    planSec.appendChild(row2);
    root.appendChild(planSec);
  }

  // ---- rhythm & investment ----
  if (psy.rhythm && psy.rhythm.available) {
    const r = psy.rhythm;
    const sec = el("div", { class: "panel" },
      el("h2", null, "Rhythm & Relational Investment"),
      el("div", { class: "desc" }, r.summary)
    );
    sec.appendChild(el("div", { class: "kpi-grid" },
      labMetric("Initiation By You", r.global_initiation_balance || 0, { key: "initiation_rate", avg: 0.5, max: 1 }),
      el("div", { class: "kpi" }, el("div", { class: "k" }, "Median Your Reply"), el("div", { class: "v" }, `${fmt(r.global_you_latency?.median_min)}m`)),
      el("div", { class: "kpi" }, el("div", { class: "k" }, "P90 Your Reply"), el("div", { class: "v" }, `${fmt(r.global_you_latency?.p90_min)}m`)),
      el("div", { class: "kpi" }, el("div", { class: "k" }, "High Burst Contacts"), el("div", { class: "v" }, fmt(r.high_burst_contacts)))
    ));
    const rowR = el("div", { class: "row" });
    const p1 = el("div", { class: "panel" }, el("h2", null, "Your response latency buckets"));
    barChart(p1, r.latency_hist_you_min || []);
    const p2 = el("div", { class: "panel" }, el("h2", null, "Partner response latency buckets"));
    barChart(p2, r.latency_hist_partner_min || [], { alt: true });
    rowR.appendChild(p1); rowR.appendChild(p2);
    sec.appendChild(rowR);

    const points = (r.per_contact || []).map(x => ({
      label: x.contact,
      x: x.energy_balance || 0,
      y: x.reciprocity || 0,
      size: x.your_messages || 0,
    }));
    const mat = el("div", { class: "panel" },
      el("h2", null, "Portfolio Matrix: Energy vs Reciprocity"),
      el("div", { class: "desc" }, "Each point is a contact. X=energy balance (negative means you send less), Y=reciprocity. Bubble size = your message count.")
    );
    scatterChart(mat, points);
    mat.appendChild(el("div", { class: "matrix-legend" }, "Interpretation: lower-right often indicates over-investment with low reciprocity; upper-right indicates mutually engaged relationships."));
    sec.appendChild(mat);

    const rRows = (r.per_contact || []).map(x => ({
      ...x,
      init: x.initiated_by_you ? 1 : 0,
    }));
    sec.appendChild(sortableTable(rRows, [
      { key: "contact", label: "Contact", render: x => el("span", { class: "contact-tag" }, x.contact) },
      { key: "your_messages", label: "Your Msgs", defaultDir: "desc" },
      { key: "partner_messages", label: "Partner Msgs", defaultDir: "desc" },
      { key: "avg_response_latency_you_min", label: "Your Avg Reply (m)", defaultDir: "asc", render: x => document.createTextNode(fmt(x.avg_response_latency_you_min)) },
      { key: "p90_latency_you_min", label: "Your P90 (m)", defaultDir: "asc", render: x => document.createTextNode(fmt(x.p90_latency_you_min)) },
      { key: "reciprocity", label: "Reciprocity", defaultDir: "desc", render: x => document.createTextNode(fmt(x.reciprocity)) },
      { key: "energy_balance", label: "Energy Balance", defaultDir: "asc", render: x => document.createTextNode(fmt(x.energy_balance)) },
      { key: "init", label: "You Initiated", defaultDir: "desc", render: x => document.createTextNode(x.initiated_by_you ? "yes" : "no") },
    ], { searchable: true, searchPlaceholder: "Filter contact…", defaultSort: "your_messages", defaultDir: "desc" }));
    root.appendChild(sec);
  }

  // ---- reflection, values, humor, actionability ----
  if (psy.reflection_analysis || psy.values_analysis || psy.humor_analysis || psy.actionability_analysis) {
    const sec = el("div", { class: "panel" },
      el("h2", null, "Growth Mechanics: Reflection, Values, Humor, Actionability"),
      el("div", { class: "desc" }, "These metrics convert self-awareness into measurable behavior change signals.")
    );
    const row = el("div", { class: "row" });
    const left = el("div", null);
    const right = el("div", null);

    if (psy.reflection_analysis) {
      const ra = psy.reflection_analysis;
      const p = el("div", { class: "panel" },
        el("h2", null, "Metacognition & Learning Evidence"),
        el("div", { class: "kpi-grid" },
          labMetric("Reflection / msg", ra.reflection_per_msg, { key: "reflection_per_msg" }),
          el("div", { class: "kpi" }, el("div", { class: "k" }, "Total Reflection Hits"), el("div", { class: "v" }, fmt(ra.reflection_total))),
          labMetric("Insight Score", ra.insight_score, { key: "score", avg: 50, max: 100 }),
          el("div", { class: "kpi" }, el("div", { class: "k" }, "Trend"), el("div", { class: "v" }, ra.trend_label || "mixed"))
        )
      );
      lineChart(p, ra.monthly_reflection || []);
      if ((ra.examples || []).length) {
        p.appendChild(el("div", { class: "mini-title" }, "Example Reflection Messages"));
        for (const ex of ra.examples.slice(0, 5)) {
          p.appendChild(el("div", { class: "example" },
            el("div", { class: "who" }, el("span", { class: "contact-tag" }, ex.contact)),
            el("div", null, ex.content)
          ));
        }
      }
      left.appendChild(p);
    }

    if (psy.values_analysis) {
      const va = psy.values_analysis;
      const p = el("div", { class: "panel" },
        el("h2", null, "Values & Identity Coherence"),
        el("div", { class: "kpi-grid" },
          labMetric("Coherence Score", va.coherence_score, { key: "score", avg: 50, max: 100 }),
          labMetric("Top-3 Value Share", va.top3_share, { key: "top3_share", avg: 0.62, max: 1 })
        )
      );
      radarChart(p, (va.radar || []).map(x => ({ label: x.label, value: x.value })));
      p.appendChild(el("div", { class: "mini-title" }, "Value Frequency"));
      barChart(p, (va.radar || []).slice(0, 8));
      right.appendChild(p);
    }

    row.appendChild(left); row.appendChild(right);
    sec.appendChild(row);

    if (psy.humor_analysis) {
      const ha = psy.humor_analysis;
      const p = el("div", { class: "panel" },
        el("h2", null, "Humor & Relational Tone"),
        el("div", { class: "kpi-grid" },
          labMetric("Humor / msg", ha.humor_per_msg, { key: "humor_per_msg" }),
          labMetric("Affiliative Share", ha.affiliative_share, { key: "affiliative_share", avg: 0.65, max: 1 }),
          labMetric("Aggressive Share", ha.aggressive_share, { key: "aggressive_share", avg: 0.10, max: 1, lowerBetter: true }),
          labMetric("Humor Health", ha.humor_health_score, { key: "score", avg: 50, max: 100 })
        )
      );
      barChart(p, ha.breakdown || []);
      sec.appendChild(p);
    }

    if (psy.actionability_analysis) {
      const aa = psy.actionability_analysis;
      const p = el("div", { class: "panel" },
        el("h2", null, "Actionability & Closure"),
        el("div", { class: "desc" }, "Measures whether conversations end in concrete action, check-in, or permissioned support.")
      );
      p.appendChild(el("div", { class: "kpi-grid" },
        labMetric("Commitments/msg", aa.commitments_per_msg, { key: "commitments_per_msg" }),
        labMetric("Check-ins/msg", aa.checkins_per_msg, { key: "checkins_per_msg" }),
        labMetric("Permissioning/msg", aa.permissioning_per_msg, { key: "permissioning_per_msg" }),
        labMetric("Closure Rate", aa.closure_rate, { key: "closure_rate", avg: 0.50, max: 1 }),
        labMetric("Actionability Score", aa.actionability_score, { key: "score", avg: 50, max: 100 })
      ));
      p.appendChild(el("div", { class: "matrix-legend" },
        "Chart removed: per-message rates and closure rate are different scales, so a shared-axis bar chart made the section look wrong.")
      );
      sec.appendChild(p);
    }
    root.appendChild(sec);
  }

  // ---- portfolio + shadow + prompts ----
  if (psy.portfolio_analysis || psy.shadow_analysis || psy.journaling_prompts) {
    const sec = el("div", { class: "panel" },
      el("h2", null, "Relational Portfolio, Shadow Signals, and Reflection Prompts")
    );
    if (psy.portfolio_analysis) {
      const pa = psy.portfolio_analysis;
      const p = el("div", { class: "panel" },
        el("h2", null, "Relational Portfolio"),
        el("div", { class: "desc" }, "Growth score = reflection + insight + attunement - distortions. Energy score = valence + gratitude - defensive/contempt markers.")
      );
      scatterChart(p, (pa.matrix_points || []).map(x => ({
        label: x.contact, x: x.energy_score, y: x.growth_score, size: x.your_messages
      })));
      p.appendChild(sortableTable(pa.matrix_points || [], [
        { key: "contact", label: "Contact", render: x => el("span", { class: "contact-tag" }, x.contact) },
        { key: "growth_score", label: "Growth", defaultDir: "desc", render: x => document.createTextNode(fmt(x.growth_score)) },
        { key: "energy_score", label: "Energy", defaultDir: "desc", render: x => document.createTextNode(fmt(x.energy_score)) },
        { key: "risk_score", label: "Risk", defaultDir: "desc", render: x => document.createTextNode(fmt(x.risk_score)) },
        { key: "attunement_rate", label: "Attunement", defaultDir: "desc", render: x => document.createTextNode((x.attunement_rate * 100).toFixed(0) + "%") },
      ], { searchable: true, searchPlaceholder: "Filter contact…", defaultSort: "risk_score", defaultDir: "desc" }));
      sec.appendChild(p);
    }
    if (psy.shadow_analysis) {
      const sh = psy.shadow_analysis;
      const detectedThemes = (sh.themes || []).filter(x => (x.value || 0) > 0);
      const examples = psy.philosophy_analysis?.jungian?.projection_examples || [];
      const p = el("div", { class: "panel" },
        el("h2", null, "Shadow / Projection Signals"),
        el("div", { class: "desc" },
          "Hypothesis prompts from charged language. Zero-value themes are hidden so the view focuses on what was actually detected.")
      );
      p.appendChild(el("div", { class: "kpi-grid" },
        labMetric("Projection Intensity", sh.projection_intensity, { key: "projection_intensity", avg: 0.05, max: 0.2, lowerBetter: true }),
        labMetric("Projection Judgment/msg", psy.you?.projection_judgment_per_msg || 0, { key: "projection_judgment_per_msg", avg: 0.03, max: 0.12, lowerBetter: true }),
        labMetric("Individuation/msg", psy.you?.individuation_per_msg || 0, { key: "individuation_per_msg", avg: 0.01, max: 0.05 })
      ));
      if (detectedThemes.length) {
        p.appendChild(el("div", { class: "mini-title" }, "Detected Theme Counts"));
        p.appendChild(sortableTable(detectedThemes, [
          { key: "label", label: "Theme" },
          { key: "value", label: "Hits", defaultDir: "desc" },
        ], { defaultSort: "value", defaultDir: "desc" }));
      } else {
        p.appendChild(el("div", { class: "matrix-legend" }, "No shadow theme buckets were detected by the current lexicon."));
      }
      if (examples.length) {
        p.appendChild(el("div", { class: "mini-title" }, "Projection-Language Examples"));
        for (const ex of examples.slice(0, 4)) {
          p.appendChild(el("div", { class: "example" },
            el("div", { class: "who" }, el("span", { class: "contact-tag" }, ex.contact)),
            el("div", null, ex.content)
          ));
        }
      }
      p.appendChild(el("div", { class: "matrix-legend" }, sh.disclaimer || ""));
      sec.appendChild(p);
    }
    if (psy.journaling_prompts) {
      const jp = psy.journaling_prompts;
      const p = el("div", { class: "panel" },
        el("h2", null, "Personalized Journaling Prompts"),
        el("div", { class: "desc" }, "Tailored prompts from your highest-impact gaps. Use 2-3 prompts weekly.")
      );
      p.appendChild(el("div", { class: "pill-row" },
        el("span", { class: "pill" }, `Worst-contact hint: ${jp.worst_contact_hint || "n/a"}`),
        el("span", { class: "pill" }, `Attunement: ${fmt((jp.attunement_rate || 0) * 100)}%`),
        el("span", { class: "pill" }, `Initiation balance: ${fmt(jp.initiation_balance)}`)
      ));
      p.appendChild(el("ol", { class: "prompt-list" }, (jp.prompts || []).map(t => el("li", null, t))));
      sec.appendChild(p);
    }
    root.appendChild(sec);
  }

  // ---- third-tier longitudinal / confidence / ROI ----
  if (psy.third_tier) {
    const t = psy.third_tier;
    const sec = el("div", { class: "panel" },
      el("h2", null, "Third-Tier Layer: Longitudinal Deltas, Confidence, Weekly ROI"),
      el("div", { class: "desc" },
        "Advanced decision layer: which contacts are improving/regressing over time, "
        + "how confident we are in each key metric, and the 5 highest-return actions for this week.")
    );

    // Confidence intervals
    if ((t.confidence_intervals || []).length) {
      const ciSec = el("div", { class: "panel" }, el("h2", null, "Confidence Intervals (low-N guardrail)"));
      ciSec.appendChild(sortableTable(t.confidence_intervals, [
        { key: "metric", label: "Metric" },
        { key: "point", label: "Point", defaultDir: "desc", render: x => document.createTextNode(fmt(x.point)) },
        { key: "lower", label: "Lower 95%", defaultDir: "desc", render: x => document.createTextNode(fmt(x.lower)) },
        { key: "upper", label: "Upper 95%", defaultDir: "desc", render: x => document.createTextNode(fmt(x.upper)) },
        { key: "n", label: "Sample Size", defaultDir: "desc", render: x => document.createTextNode(fmt(x.n)) },
      ], { defaultSort: "n", defaultDir: "desc" }));
      ciSec.appendChild(el("div", { class: "matrix-legend" }, t.notes || ""));
      sec.appendChild(ciSec);
    }

    // Contact longitudinal deltas
    const deltas = t.contact_deltas || [];
    const dSec = el("div", { class: "panel" },
      el("h2", null, "Contact Longitudinal Delta Scores"),
      el("div", { class: "desc" },
        "Each contact compares first half vs second half of your outgoing messages. "
        + "Positive ROI delta means empathy/repair/reflection improved and distortions dropped.")
    );
    if (deltas.length) {
      barChart(dSec, deltas.slice(0, 12).map(x => ({ label: x.contact.slice(-4), value: x.roi_delta_score })));
      dSec.appendChild(sortableTable(deltas, [
        { key: "contact", label: "Contact", render: x => el("span", { class: "contact-tag" }, x.contact) },
        { key: "messages", label: "Msgs", defaultDir: "desc" },
        { key: "delta_empathy", label: "Δ Empathy", defaultDir: "desc", render: x => document.createTextNode(fmt(x.delta_empathy)) },
        { key: "delta_repair", label: "Δ Repair", defaultDir: "desc", render: x => document.createTextNode(fmt(x.delta_repair)) },
        { key: "delta_reflection", label: "Δ Reflection", defaultDir: "desc", render: x => document.createTextNode(fmt(x.delta_reflection)) },
        { key: "delta_distortions", label: "Δ Distort", defaultDir: "asc", render: x => document.createTextNode(fmt(x.delta_distortions)) },
        { key: "roi_delta_score", label: "ROI Delta", defaultDir: "desc", render: x => document.createTextNode(fmt(x.roi_delta_score)) },
      ], { searchable: true, searchPlaceholder: "Filter contact…", defaultSort: "roi_delta_score", defaultDir: "desc" }));
    } else {
      dSec.appendChild(el("div", { class: "muted" }, "Not enough per-contact message volume for longitudinal deltas yet."));
    }
    sec.appendChild(dSec);

    // Weekly top-5 ROI actions
    const acts = t.top_roi_actions_weekly || [];
    const aSec = el("div", { class: "panel" },
      el("h2", null, "Top-5 Weekly ROI Actions"),
      el("div", { class: "desc" },
        "Prioritized by expected behavioral impact versus effort. Treat this as your weekly operating checklist.")
    );
    if (acts.length) {
      for (const a of acts) {
        aSec.appendChild(el("div", { class: "practice" },
          el("h3", null, a.action),
          el("div", { class: "when" }, `Effort: ${a.effort || "n/a"} · Priority: ${fmt(a.priority_score)}`),
          el("div", { class: "script" }, a.why),
          el("div", { class: "metric" }, `Expected uplift: ${a.expected_uplift}`)
        ));
      }
    } else {
      aSec.appendChild(el("div", { class: "muted" }, "No weekly ROI actions generated."));
    }
    sec.appendChild(aSec);

    root.appendChild(sec);
  }

  // ---- emotion radar (you vs partner) ----
  const emoSec = el("div", { class: "panel" },
    el("h2", null, "Emotional palette"),
    el("div", { class: "desc" },
      "Plutchik-style emotion categories. Compares the words you used in your " +
      "outgoing messages against what your contacts wrote to you. Mismatches " +
      "are useful — e.g. consistent partner-fear without you-trust can mean " +
      "soothing language is missing.")
  );
  const cats = Object.keys(psy.you.emotions);
  const youPoints = cats.map(c => ({ label: c, value: psy.you.emotions[c] || 0 }));
  const partnerPoints = cats.map(c => ({ label: c, value: psy.partner.emotions[c] || 0 }));
  const row = el("div", { class: "row" });
  const youCol = el("div", null, el("h3", { style: { margin: "0 0 6px", fontSize: "13px", color: "var(--muted)" } }, "You"));
  radarChart(youCol, youPoints);
  const partnerCol = el("div", null, el("h3", { style: { margin: "0 0 6px", fontSize: "13px", color: "var(--muted)" } }, "Contacts"));
  radarChart(partnerCol, partnerPoints);
  row.appendChild(youCol);
  row.appendChild(partnerCol);
  emoSec.appendChild(row);

  const breadthLine = el("div", { class: "muted", style: { marginTop: "12px", fontSize: "12px" } },
    `Distinct emotion words used by you: ${fmt(psy.you.emotion_breadth)} ` +
    `(${psy.you.distinct_emotion_words.slice(0, 24).join(", ")}` +
    (psy.you.distinct_emotion_words.length > 24 ? "…" : "") + ")"
  );
  emoSec.appendChild(breadthLine);
  root.appendChild(emoSec);

  // ---- per-contact attunement table ----
  const attSec = el("div", { class: "panel" },
    el("h2", null, "Per-contact attunement"),
    el("div", { class: "desc" },
      "For each contact, distress moments are partner messages with at least " +
      "one negative-valence word and more negative than positive signal. An attuned response is your next outgoing " +
      "message within 4 hours that carried any empathy / repair / curiosity " +
      "marker. Sort by attunement to find the relationships where the gap is " +
      "widest.")
  );

  const overall = psy.overall_attunement || {};
  const comps = overall.attunement_components || {};
  const antiComps = overall.anti_attunement_components || {};
  const totalEpisodes = overall.distress_episodes || 0;

  const attMetricsSec = el("div", { class: "row", style: { marginBottom: "24px" } });

  const labelMap = {
    empathy: "Empathy",
    repair: "Repair",
    curiosity: "Curiosity / Inquiry",
    permission: "Permissioning / Ask",
    gratitude: "Gratitude",
    defensiveness: "Defensiveness / Invalidation",
    solutioning: "Premature Solutioning"
  };

  const compList = el("div", { class: "lab", style: { padding: "16px", background: "var(--panel-2)", borderRadius: "8px", border: "1px solid var(--border)" } },
    el("h3", { style: { margin: "0 0 12px", fontSize: "13px", fontWeight: "600", textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--good)" } }, "Attunement Response Signals (Supportive)"),
    Object.entries(comps).map(([k, v]) => {
      const pct = totalEpisodes ? Math.round(v / totalEpisodes * 100) : 0;
      return el("div", { style: { marginBottom: "12px" } },
        el("div", { class: "lab-top" },
          el("div", { class: "lab-name" }, labelMap[k] || k),
          el("div", { class: "lab-value" }, `${v} hits (${pct}%)`)
        ),
        el("div", { class: "meter" }, el("span", { style: { width: pct + "%" } }))
      );
    })
  );

  const antiList = el("div", { class: "lab", style: { padding: "16px", background: "var(--panel-2)", borderRadius: "8px", border: "1px solid var(--border)" } },
    el("h3", { style: { margin: "0 0 12px", fontSize: "13px", fontWeight: "600", textTransform: "uppercase", letterSpacing: "0.04em", color: "var(--bad)" } }, "Anti-Attunement Response Signals (Ruptures)"),
    Object.entries(antiComps).map(([k, v]) => {
      const pct = totalEpisodes ? Math.round(v / totalEpisodes * 100) : 0;
      return el("div", { style: { marginBottom: "12px" } },
        el("div", { class: "lab-top" },
          el("div", { class: "lab-name" }, labelMap[k] || k),
          el("div", { class: "lab-value" }, `${v} hits (${pct}%)`)
        ),
        el("div", { class: "meter" }, el("span", { style: { width: pct + "%", background: "linear-gradient(90deg, var(--bad), var(--warn))" } }))
      );
    })
  );

  attMetricsSec.appendChild(compList);
  attMetricsSec.appendChild(antiList);
  attSec.appendChild(attMetricsSec);

  const cols = [
    { key: "contact", label: "Contact",
      render: r => el("span", { class: "contact-tag" }, r.contact) },
    { key: "messages_you", label: "Your msgs", defaultDir: "desc",
      render: r => document.createTextNode(fmt(r.you.messages)) },
    { key: "distress", label: "Distress moments", defaultDir: "desc",
      render: r => document.createTextNode(fmt(r.distress_episodes)) },
    { key: "attuned", label: "Attuned", defaultDir: "desc",
      render: r => document.createTextNode(fmt(r.attuned_responses)) },
    { key: "missed", label: "Missed", defaultDir: "desc",
      render: r => document.createTextNode(fmt(r.missed_responses)) },
    { key: "anti_patterns", label: "Anti-Patterns", defaultDir: "desc",
      render: r => {
        const v = r.anti_patterns;
        const txt = fmt(v);
        const sp = el("span", null, txt);
        if (v > 0) {
          sp.style.color = "var(--bad)";
          sp.style.fontWeight = "600";
        }
        return sp;
      }
    },
    { key: "repair_latency", label: "Repair Latency", defaultDir: "asc",
      render: r => {
        const v = r.avg_repair_msgs;
        if (!v) return document.createTextNode("—");
        const sp = el("span", null, v.toFixed(1) + " msgs");
        if (v > 3.0) {
          sp.style.color = "var(--warn)";
        } else {
          sp.style.color = "var(--good)";
        }
        return sp;
      }
    },
    { key: "recommendation", label: "Recommendation",
      render: r => {
        if (!r.anti_patterns) return document.createTextNode("—");
        const comps = r.anti_attunement_components || {};
        const sol = comps.solutioning || 0;
        const def = comps.defensiveness || 0;
        if (sol === 0 && def === 0) return document.createTextNode("—");
        const txt = sol > def ? "Validate feelings before offering solutions." : "Accept influence without counter-attacking.";
        const sp = el("span", null, txt);
        sp.style.fontSize = "0.85em";
        sp.style.color = "var(--text-muted)";
        sp.style.maxWidth = "200px";
        sp.style.display = "inline-block";
        sp.style.lineHeight = "1.2";
        return sp;
      }
    },
    { key: "rate", label: "Attunement",
      render: r => {
        const v = r.attunement_rate;
        const txt = r.distress_episodes ? (v * 100).toFixed(0) + "%" : "—";
        const band = r.distress_episodes < 3 ? "" : (v >= 0.45 ? "good" : v >= 0.25 ? "amber" : "red");
        const sp = el("span", null, txt);
        if (band) {
          sp.style.color = band === "good" ? "var(--good)" : band === "amber" ? "var(--warn)" : "var(--bad)";
          sp.style.fontWeight = "600";
        }
        return sp;
      }
    },
    { key: "empathy_pm", label: "Empathy/msg", defaultDir: "desc",
      render: r => document.createTextNode(fmtMetricValue(r.you.empathy_per_msg, "empathy_per_msg")) },
    { key: "questions_pm", label: "Q/msg", defaultDir: "desc",
      render: r => document.createTextNode(fmtMetricValue(r.you.questions_per_msg, "questions_per_msg")) },
    { key: "distortions_pm", label: "Distort/msg", defaultDir: "asc",
      render: r => document.createTextNode(fmtMetricValue(r.you.distortions_per_msg, "distortions_per_msg")) },
  ];
  // Flatten sort keys onto the row.
  const tableRows = psy.per_contact.map(r => ({
    ...r,
    messages_you:  r.you.messages,
    distress:      r.distress_episodes,
    attuned:       r.attuned_responses,
    missed:        r.missed_responses,
    anti_patterns: r.anti_patterns || 0,
    avg_repair_msgs: r.avg_repair_messages || 0.0,
    anti_attunement_components: r.anti_attunement_components || {},
    rate:          r.distress_episodes ? r.attunement_rate : -1,
    empathy_pm:    r.you.empathy_per_msg,
    questions_pm:  r.you.questions_per_msg,
    distortions_pm: r.you.distortions_per_msg,
  })).filter(r => (r.distortions_pm || 0) > 0);
  attSec.appendChild(sortableTable(tableRows, cols, {
    searchable: true, searchPlaceholder: "Filter by contact tag…",
    defaultSort: "distress", defaultDir: "desc",
  }));
  root.appendChild(attSec);

  // ---- trajectory ----
  if (psy.trajectory && psy.trajectory.available) {
    const trajSec = el("div", { class: "panel" },
      el("h2", null, "Trajectory"),
      el("div", { class: "desc" },
        "Comparing the first half of your message timeline to the second " +
        "half. Improving/regressing is judged against the direction that's " +
        "developmentally healthier for each metric.")
    );
    const labels = {
      empathy_per_msg:    "Empathy markers / msg",
      questions_per_msg:  "Questions / msg",
      distortions_per_msg:"Distortions / msg",
      repair_per_msg:     "Repair / msg",
      self_other_ratio:   "Self/Other ratio",
      valence_per_msg:    "Avg valence / msg",
      causal_per_msg:     "Causal-insight / msg",
    };
    const tbl = el("table");
    const head = el("thead", null, el("tr", null,
      el("th", null, "Metric"), el("th", null, "Early"),
      el("th", null, "Late"),  el("th", null, "Δ"), el("th", null, "Direction")
    ));
    tbl.appendChild(head);
    const body = el("tbody");
    for (const r of psy.trajectory.rows) {
      const tr = el("tr",
        null,
        el("td", null, labels[r.key] || r.key),
        el("td", null, fmtMetricValue(r.early, r.key)),
        el("td", null, fmtMetricValue(r.late, r.key)),
        el("td", { class: "delta " + r.direction },
          fmtSignedDelta(r.delta)),
        el("td", { class: "delta " + r.direction }, r.direction)
      );
      body.appendChild(tr);
    }
    tbl.appendChild(body);
    trajSec.appendChild(tbl);
    root.appendChild(trajSec);
  }

  // ---- monthly chart ----
  if (psy.monthly && psy.monthly.length) {
    const mSec = el("div", { class: "panel" },
      el("h2", null, "Monthly empathy markers per outgoing message"),
      el("div", { class: "desc" },
        "Tracking explicit validation language over time. Steady or rising " +
        "is what you want.")
    );
    lineChart(mSec, psy.monthly.map(m => ({ label: m.month, value: m.empathy_per_msg })),
      { width: 1100 });
    root.appendChild(mSec);

    const dSec = el("div", { class: "panel" },
      el("h2", null, "Monthly distortion words per outgoing message"),
      el("div", { class: "desc" },
        "Lower is better. Spikes often map onto specific high-stress weeks; " +
        "useful for connecting communication shifts to life context.")
    );
    lineChart(dSec, psy.monthly.map(m => ({ label: m.month, value: m.distortions_per_msg })),
      { width: 1100 });
    root.appendChild(dSec);
  }
}

function renderRedactions() {
  const root = document.getElementById("tab-redactions");
  root.innerHTML = "";

  const rep = DATA.redaction_report || {};
  const reductions = rep.redactions || {};
  const cards = el("div", { class: "cards" },
    statCard("Conversations kept", rep.conversations_kept),
    statCard("Messages kept", rep.messages_kept),
    statCard("Rows w/o text", rep.rows_without_text_payload),
    statCard("Parse errors", rep.parse_errors),
  );
  root.appendChild(cards);

  const redType = el("div", { class: "panel" },
    el("h2", null, "Redactions performed by type"),
    el("div", { class: "desc" }, "How many matches the redactor replaced before writing conversations.jsonl.")
  );
  const redData = Object.keys(reductions).map(k => ({ label: k, value: reductions[k] }));
  if (redData.length) barChart(redType, redData);
  else redType.appendChild(el("div", { class: "muted" }, "No redactions reported."));
  root.appendChild(redType);

  const tokens = DATA.redaction_tokens_in_corpus || {};
  const tokRows = Object.entries(tokens).map(([token, count]) => ({ token, count }));
  const tokPanel = el("div", { class: "panel" },
    el("h2", null, "Redaction tokens that survived into the corpus"),
    el("div", { class: "desc" },
      "Each row is a token actually present in the post-redaction text. " +
      "[CONTACT_xxxxxxxx] tokens come from the conversation header rewrite; the others are PII placeholders.")
  );
  if (tokRows.length) {
    tokPanel.appendChild(sortableTable(tokRows, [
      { key: "token", label: "Token" },
      { key: "count", label: "Count", defaultDir: "desc" },
    ], { searchable: true, searchPlaceholder: "Filter tokens…", defaultSort: "count", defaultDir: "desc" }));
  } else {
    tokPanel.appendChild(el("div", { class: "muted" }, "No redaction tokens detected in the corpus."));
  }
  root.appendChild(tokPanel);
}

// ---------- nav ----------
const TABS = [
  { id: "overview",   label: "Overview",   render: renderOverview },
  { id: "contacts",   label: "Contacts",   render: renderContacts },
  { id: "content",    label: "Content",    render: renderContent },
  { id: "psychology", label: "Psychology", render: renderPsychology },
  { id: "redactions", label: "Redactions", render: renderRedactions },
];

(function init() {
  const meta = document.getElementById("meta-line");
  const g = DATA.global;
  meta.textContent =
    `${fmt(g.conversations)} conversations · ${fmt(g.messages)} messages · ` +
    `generated ${DATA.generated_at_utc}`;

  const nav = document.getElementById("nav");
  TABS.forEach((tab, i) => {
    const btn = el("button", {
      class: i === 0 ? "active" : "",
      onclick: () => {
        document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        document.querySelectorAll("main section").forEach(s => s.classList.remove("active"));
        document.getElementById("tab-" + tab.id).classList.add("active");
      }
    }, tab.label);
    nav.appendChild(btn);
  });

  TABS.forEach(t => t.render());
})();
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations", required=True)
    parser.add_argument("--redaction-report", required=True)
    parser.add_argument("--out-html", required=True)
    parser.add_argument("--no-examples", action="store_true", help="omit raw message examples from psychology recommendations")
    parser.add_argument("--safe-export", action="store_true", help="omit examples and hash contact identifiers in the output HTML")
    parser.add_argument("--hash-contacts", action="store_true", help="hash contact identifiers while keeping other report details")
    args = parser.parse_args()

    conv_path = Path(args.conversations)
    report_path = Path(args.redaction_report)
    out_html = Path(args.out_html)

    if not conv_path.exists():
        raise FileNotFoundError(f"missing conversations file: {conv_path}")

    convos: list[dict] = []
    for raw in conv_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        convos.append(json.loads(raw))

    redaction_report: dict = {}
    if report_path.exists():
        try:
            redaction_report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            log("WARN", f"could not parse redaction report: {exc}")

    payload = assemble_payload(
        convos,
        redaction_report,
        {"conversations": str(conv_path), "redaction_report": str(report_path)},
        include_examples=not args.no_examples,
        safe_export=args.safe_export,
        hash_contacts=args.hash_contacts,
    )

    # JSON gets dropped into a <script type="application/json"> tag. The browser
    # only treats `</script>` as a terminator inside that block, so neutralize
    # any literal closing tag by escaping the slash. Everything else is safe.
    payload_json = json.dumps(payload, ensure_ascii=False)
    payload_json = payload_json.replace("</", "<\\/")

    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_json)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")

    size_kb = out_html.stat().st_size / 1024.0
    log(
        "INFO",
        f"wrote {out_html} ({size_kb:.0f} KB) "
        f"conversations={payload['global']['conversations']} "
        f"messages={payload['global']['messages']}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
