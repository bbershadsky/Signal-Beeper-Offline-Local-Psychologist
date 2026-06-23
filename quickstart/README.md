# Airgapped NixOS Quickstart

This quickstart processes a Signal DB into anonymized, analysis-ready outputs with one command.

## What You Get

- Mocked smoke test first (while still connected) to verify tooling
- Mandatory offline gate before real data processing
- Deterministic redaction and chunked analysis export
- Verbose per-stage logs for NixOS debugging

## Folder Layout

- `input/signal/` - put your real `db.sqlite` and `config.json` here
- `config/runtime.env` - runtime toggles (copy from example)
- `config/profile.yaml` - style priorities and filter defaults
- `logs/` - stage and summary logs
- `out/` - pipeline artifacts

## First-Time Setup

1. Copy runtime config:

```bash
cp config/runtime.env.example config/runtime.env
```

2. Put files in:

- `./input/signal/db.sqlite`
- `./input/signal/key.txt` (recommended; plaintext SQLCipher hex key)
- `./input/signal/config.json` (optional fallback only for older setups with plaintext `key`)

## Run (NixOS / Linux)

```bash
nix develop -c bash ./bootstrap.sh
```

Optional flags:

- `--debug` for verbose logs
- `--dry-run` to validate steps without mutating outputs

If your host keeps a default LAN route while WAN is disconnected, set:

```bash
OFFLINE_ASSERT_MODE=lan_only
```

To override runtime values for a single run, pass inline or export:

```bash
OFFLINE_ASSERT_MODE=lan_only nix develop -c bash ./bootstrap.sh --debug
# or
export OFFLINE_ASSERT_MODE=lan_only
```

## Run (Windows 10 / PowerShell)

The same pipeline runs on Windows 10 via `bootstrap.ps1`, which mirrors `bootstrap.sh` stage-for-stage. Nix is not required.

### Prerequisites

Install these once (open a new PowerShell after each install so `PATH` updates):

- Python 3.10+ — [python.org installer](https://www.python.org/downloads/windows/) or `winget install Python.Python.3.12`
- SQLCipher Python bindings — `python -m pip install --user sqlcipher3-wheels`
  - This ships SQLCipher built into a wheel; no `sqlcipher.exe` is needed.
  - There is no `sqlcipher` package in the default Scoop main bucket; the wheel is the recommended path on Windows.
  - If you already have `sqlcipher.exe` on `PATH` (custom build, third-party bucket), the scripts will use it instead.
- PyYAML — `python -m pip install --user pyyaml`

Verify:

```powershell
python --version
python -c "import sqlcipher3; print('sqlcipher', sqlcipher3.__file__)"
python -c "import yaml; print('yaml', yaml.__version__)"
```

### One-time PowerShell execution policy

If you have never run a local `.ps1` script, allow signed/local scripts for the current user:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### First-time setup

```powershell
Copy-Item .\config\runtime.env.example .\config\runtime.env
```

Place input files under `.\input\signal\`:

- `.\input\signal\db.sqlite`
- `.\input\signal\key.txt` (preferred; plaintext SQLCipher hex key)
- `.\input\signal\config.json` (optional fallback)

### Run

```powershell
.\bootstrap.ps1
```

Optional flags:

- `-DebugMode` for verbose logs (mirrors `--debug`)
- `-DryRun`   to validate steps without mutating outputs

To override runtime values for a single run, set environment variables in the same shell first:

```powershell
$env:OFFLINE_ASSERT_MODE = 'lan_only'
.\bootstrap.ps1 -DebugMode
```

Notes for Windows hosts:

- Bootstrap writes the same artifacts to `.\out\` and `.\logs\` as the bash version.
- The extractor auto-selects a SQLCipher backend: `sqlcipher3` Python module first, then the `sqlcipher` CLI. Force one with `--backend python` or `--backend cli` if you need to.
- The offline-route probe uses `route print 0.0.0.0` instead of `ip route`.
- HTTP reachability falls back to `urllib` when `curl.exe` is not on `PATH`.
- `RUN_TRAINING=true` on Linux runs `run_training.sh` when sample thresholds are met; on Windows, training remains manual even when enabled.

## Expected Flow

1. Preflight checks
2. Mocked smoke test
3. Offline confirmation + network assertions
4. Real extraction
5. Redaction + structuring
6. Training sample preparation (optional artifact)
7. Build redacted cache
8. Export chunked analysis files
9. Build self-contained HTML report (`analysis.html`)

## Beeper Message Import Workflow

Use this when your source is Beeper Desktop instead of Signal. The exporter reads Beeper's local SQLite cache through a temporary snapshot, appends only rows newer than the saved checkpoint, and writes durable JSONL. This SQLite workflow does not require Beeper API or MCP mode.

From the repository root:

```powershell
python .\beeper_to_jsonl.py
```

Default paths:

- Input DB: `%APPDATA%\BeeperTexts\index.db`
- Raw output: `.\beeper_messages.jsonl`
- Resume state: `.\beeper_state.json`

Useful options:

```powershell
# Start over; the old JSONL is backed up first.
python .\beeper_to_jsonl.py --reset

# Test on a small batch.
python .\beeper_to_jsonl.py --limit 500

# Use explicit paths.
python .\beeper_to_jsonl.py `
  --db "$env:APPDATA\BeeperTexts\index.db" `
  --output .\beeper_messages.jsonl `
  --state .\beeper_state.json
```

The log is intentionally compact so deltas are easy to compare between runs:

```text
[beeper] scan since_row=409212 raw_newer=42
[beeper] done +38 msgs total=120,418 row 409212->409987 raw_newer=42 1.42s out=beeper_messages.jsonl state=beeper_state.json
```

`beeper_state.json` also keeps a rolling `history` with the last run's `messages_added`, `raw_candidates`, `previous_row_id`, `last_row_id`, `total_exported_messages`, and `duration_s`.

To feed Beeper data into the same redacted analysis workflow:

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

The compatibility entrypoint `beeper_sqlite_jsonl.py` calls the same exporter, so older commands using that filename still work.

## Beeper API / MCP Mode

The local Beeper SQLite importer above does not need Beeper API or MCP. Enable Beeper API/MCP only when you want a live integration or an MCP-capable agent to query Beeper Desktop directly.

Current Beeper Desktop setup:

1. Open Beeper Desktop.
2. Go to Settings -> Developers.
3. Enable the Desktop API. Beeper should show the local server running with MCP on port `23373`.
4. For MCP clients, use Settings -> Developers -> MCP and follow the generated client setup.
5. For direct API calls, create an approved connection token from Settings -> Integrations and store it in an ignored local `.env` or `runtime.env` file:

```powershell
BEEPER_ACCESS_TOKEN=replace-with-your-local-token
BEEPER_BASE_URL=http://localhost:23373
```

API requests and MCP endpoints accept bearer auth:

```text
Authorization: Bearer <your_token>
```

Do not commit Beeper tokens, `.mcp.json`, `.env`, `runtime.env`, or exported message JSONL.

## Key Handling

Preferred input for real extraction:

- `./input/signal/key.txt`

The file should contain the plaintext SQLCipher hex key only.

If `config.json` contains `encryptedKey`, that file is not directly usable on the airgapped host. In that case bootstrap will prefer `key.txt` and log which source it used.

During extraction, the script will automatically try several SQLCipher open modes:

- hex key + compatibility 4
- hex key + compatibility 3
- text key + compatibility 4
- text key + compatibility 3
- no-key probe (to detect unexpectedly plaintext DBs)

If all attempts fail, the logs usually indicate a wrong key, wrong DB/profile pairing, or unsupported DB parameters.

## KPI / Metrics Coverage (and Why)

The analysis scripts (especially `scripts/psych_metrics.py`) compute message-level features and roll them into contact-level, monthly, and portfolio-level KPIs. The goal is to track communication quality, emotional regulation, and change over time (not just raw volume).

### Core interaction KPIs

- **Attunement after partner distress** (`overall_attunement.rate`, plus per-contact rates): checks whether responses to negative emotional bids include empathy/repair/curiosity; this is the strongest signal for co-regulation quality.
- **Empathy markers per message**: tracks explicit validation language; included because being emotionally accurate and explicit tends to reduce escalation.
- **Repair markers per message**: captures apology/ownership/re-pairing moves; included because repair predicts conflict recovery.
- **Curiosity / question rate** (`questions_per_msg`, `curiosity_per_msg`): measures whether conversations invite perspective-taking rather than monologue/defense.
- **Distortion rate** (`distortions_per_msg` from absolutist + shoulds + labeling + catastrophizing): included as a cognitive load/rumination risk indicator.

### Balance and tone KPIs

- **Valence balance** (`valence_per_msg`, positive vs negative markers): tracks whether tone drifts chronically negative or remains emotionally workable.
- **Self/other language balance** (`self_other_ratio`, `we_to_i_ratio`): included to flag over-self-focus or over-accommodation patterns.
- **Boundary and agency language** (`boundary_per_msg`, `agency_per_msg`, `acceptance_per_msg`, `control_per_msg`): measures assertiveness vs control-striving, useful for interpersonal stability.
- **Defensiveness / solutioning / permissioning / check-ins**: included to distinguish premature fixing, reactive stance, and consent-based support behavior.
- **Profanity and contempt proxies** (`profanity_per_msg`, labeling-heavy examples): risk signals for harsh startup and trust erosion.

### Emotional range KPIs

- **Emotion category counts** (`emotions`) and **emotion breadth** (`emotion_breadth`, `distinct_emotion_words`): included because emotional granularity is linked to better regulation and clearer needs expression.
- **Vulnerability rate** (`vulnerability_per_msg`): tracks willingness to disclose internal state; useful for identifying avoidant vs open dynamics.
- **Reflection and causal-insight rates** (`reflection_per_msg`, `causal_per_msg`): included as meaning-making markers associated with adaptive processing after stress.

### Values, humor, and shadow-pattern KPIs

- **Values cluster frequencies** (`values`: autonomy, mastery, connection, contribution, curiosity, integrity, play, growth): included to map motivational themes and identity coherence over time.
- **Humor profile + humor health** (`humor` types and `humor_health_score`): distinguishes affiliative/playful humor from aggressive humor to gauge relational climate.
- **Shadow-theme frequencies** (`shadow`: control, avoidance, rigidity, judgment): included as pattern-detection for recurring interpersonal blind spots.

### Structure, trajectory, and outcome KPIs

- **Rhythm / pacing metrics** (`burst_score`, reciprocity, energy balance): included to surface imbalance in conversational turn-taking and pressure.
- **Monthly trajectory metrics** (`monthly` rollups, `insight_score`, trend comparisons): included to answer "are we improving?" instead of only "where are we now?"
- **Per-contact portfolio ranking** (`growth_score`, `energy_score`, `risk_score`, top growth/risk contacts): helps prioritize which relationships deserve focused intervention first.
- **Actionability metrics** (`closure_rate`, `actionability_score`, prioritized actions): ensures analysis turns into concrete behavior changes.
- **Intervention ROI deltas** (`roi_delta_score` style outputs): included to estimate where behavioral shifts are likely to produce highest relational gains.

### Composite / interpretive score families

- **Scorecard bands** (green/amber/red thresholds): provides quick triage across core KPIs for non-technical review.
- **Attachment-style profile** (secure-base / anxious activation / avoidant deactivation): summarizes behavioral tendency under stress using communication features.
- **Stoic-practice profile** (wisdom, courage, justice, temperance + control ratio): reframes metrics into practical self-regulation virtues.
- **Formulation + recommendations + growth plan + journaling prompts**: converts metric signals into "why this pattern might happen" and "what to do next."

### Confidence / interpretation guardrails

- **Confidence intervals on event rates** (Wilson-style approximation): included so low-sample metrics are treated cautiously and not overinterpreted.
- **Examples buckets** (distortion, contempt, empathy snippets): grounds numeric KPIs with concrete text evidence for auditability.

## Main Outputs

- `./out/raw_messages.jsonl`
- `./out/conversations.jsonl`
- `./out/train.jsonl`
- `./out/val.jsonl`
- `./out/redacted_cache.json`
- `./out/analysis_combined.txt`
- `./out/analysis_chunks.jsonl`
- `./out/analysis.html` — self-contained interactive report (open in any browser, no internet required)
- `../beeper_messages.jsonl` — incremental raw Beeper export when using the Beeper workflow (repo root)
- `./out/beeper_conversations.jsonl` and `./out/beeper_analysis.html` — redacted Beeper analysis artifacts
- `./logs/smoke_test_report.json`
- `./logs/redaction_report.json`
- `./logs/bootstrap.log`
