# TBT Conversation Analysis Toolkit

TBT turns local Signal or Beeper message history into redacted, analysis-ready artifacts. The project is designed for local-first workflows: raw chat databases, SQLCipher keys, access tokens, exported JSONL, logs, and generated reports should stay on your machine and out of source control.

## What This Repo Does

- Extracts Signal Desktop messages from a local SQLCipher `db.sqlite`.
- Exports Beeper Desktop's local SQLite cache into durable incremental JSONL.
- Redacts and groups raw messages into conversations.
- Builds training splits, redacted caches, chunked analysis files, and a self-contained HTML report.
- Runs a mocked smoke test before touching real data.

The detailed one-command pipeline lives in `quickstart/`. Use the root scripts for Beeper cache export and the `quickstart/scripts/` pipeline for Signal extraction, redaction, and analysis.

## Safety Before Publishing

Before pushing this repository anywhere public, keep these files local:

- Signal inputs: `db.sqlite`, `key.txt`, `config.json`.
- Beeper inputs: `index.db`, `beeper_messages.jsonl`, `beeper_state.json`.
- Runtime secrets: `quickstart/config/runtime.env`, `.env`, `.mcp.json`, API tokens, MCP config.
- Generated artifacts: `quickstart/out/`, `quickstart/logs/`, root `*.jsonl`, reports, caches, and archives.

This repo includes a defensive `.gitignore` for those paths. If a sensitive file was already committed before adding `.gitignore`, remove it from Git history before open sourcing.

## Setup

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install sqlcipher3-wheels pyyaml
```

### Linux / NixOS

```bash
cd quickstart
nix develop
```

Without Nix, install Python 3.10+, PyYAML, and either `sqlcipher3` Python bindings or a `sqlcipher` CLI on `PATH`.

## Signal Import Workflow

Signal import uses the airgapped quickstart pipeline.

1. Copy the runtime config:

```powershell
Copy-Item .\quickstart\config\runtime.env.example .\quickstart\config\runtime.env
```

2. Place Signal Desktop files under `quickstart/input/signal/`:

- `db.sqlite` - Signal Desktop SQLCipher database.
- `key.txt` - preferred plaintext SQLCipher hex key.
- `config.json` - optional legacy fallback only when it contains plaintext `key`.

3. Run the pipeline:

```powershell
cd .\quickstart
.\bootstrap.ps1
```

On Linux/NixOS:

```bash
cd quickstart
nix develop -c bash ./bootstrap.sh
```

The bootstrap flow runs preflight checks, a mocked smoke test, an offline confirmation, Signal extraction, redaction, training sample prep, cache generation, analysis chunk export, and HTML report generation.

Useful runtime toggles in `quickstart/config/runtime.env`:

- `CONFIRM_OFFLINE=ASK|YES`
- `OFFLINE_ASSERT_MODE=strict|lan_only|none`
- `RUN_TRAINING=false|true`
- `ANALYSIS_CHUNK_WORDS=1200`
- `ANALYSIS_CHUNK_OVERLAP_WORDS=120`

## Beeper SQLite Import Workflow

Use this path when your source is Beeper Desktop's local cache. This does not require Beeper API or MCP mode.

Default input:

```text
%APPDATA%\BeeperTexts\index.db
```

Export messages:

```powershell
python .\beeper_to_jsonl.py
```

Useful options:

```powershell
python .\beeper_to_jsonl.py --limit 500
python .\beeper_to_jsonl.py --reset
python .\beeper_to_jsonl.py `
  --db "$env:APPDATA\BeeperTexts\index.db" `
  --output .\beeper_messages.jsonl `
  --state .\beeper_state.json
```

The exporter snapshots the Beeper SQLite DB before reading it, appends only rows newer than `beeper_state.json`, and writes `beeper_messages.jsonl`.

Feed the Beeper export into redaction and report generation:

```powershell
python .\quickstart\scripts\parse_and_redact.py `
  --raw-jsonl .\beeper_messages.jsonl `
  --out-conversations .\quickstart\out\beeper_conversations.jsonl `
  --redaction-report .\quickstart\logs\beeper_redaction_report.json

python .\quickstart\scripts\build_analysis_html.py `
  --conversations .\quickstart\out\beeper_conversations.jsonl `
  --redaction-report .\quickstart\logs\beeper_redaction_report.json `
  --out-html .\quickstart\out\beeper_analysis.html `
  --safe-export
```

`beeper_sqlite_jsonl.py` is a compatibility wrapper around the same exporter.

## Beeper API / MCP Mode

The current repo does not need Beeper API or MCP to import Beeper's local SQLite cache. Enable API/MCP only if you are building a live Beeper integration, using an agent to query Beeper directly, or replacing the SQLite export path with API calls.

To enable it in Beeper Desktop:

1. Open Beeper Desktop.
2. Go to Settings -> Developers.
3. Enable the Desktop API. Beeper should show the local server running with MCP on port `23373`.
4. For MCP clients, use Settings -> Developers -> MCP and follow Beeper's generated client setup.
5. For direct API access, create an approved connection token from Settings -> Integrations, then store it in an ignored local env file:

```powershell
@'
BEEPER_ACCESS_TOKEN=replace-with-your-local-token
BEEPER_BASE_URL=http://localhost:23373
'@ | Set-Content .env
```

API requests and MCP endpoints use bearer auth:

```text
Authorization: Bearer <your_token>
```

Keep API/MCP local unless you understand the remote-access risks. The default local server is intended to bind to localhost.

## Main Outputs

- `quickstart/out/raw_messages.jsonl`
- `quickstart/out/conversations.jsonl`
- `quickstart/out/train.jsonl`
- `quickstart/out/val.jsonl`
- `quickstart/out/redacted_cache.json`
- `quickstart/out/analysis_chunks.jsonl`
- `quickstart/out/analysis_combined.txt`
- `quickstart/out/analysis.html`
- `beeper_messages.jsonl`
- `quickstart/out/beeper_conversations.jsonl`
- `quickstart/out/beeper_analysis.html`

These outputs can contain sensitive personal data even after redaction. Treat them as local artifacts.

## References

- Detailed quickstart: `quickstart/README.md`
- Signal input folder notes: `quickstart/input/signal/README.md`
- Beeper Desktop API docs: https://developers.beeper.com/desktop-api
- Beeper API authentication docs: https://developers.beeper.com/desktop-api/auth
