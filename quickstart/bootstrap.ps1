#requires -Version 5.1
[CmdletBinding()]
param(
    [switch]$DebugMode,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$PSDefaultParameterValues['*:Encoding'] = 'utf8'

$QuickstartDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RootDir       = $QuickstartDir
$ScriptsDir    = Join-Path $QuickstartDir 'scripts'
$ConfigDir     = Join-Path $QuickstartDir 'config'
$InputDir      = Join-Path $QuickstartDir 'input\signal'
$OutDir        = Join-Path $QuickstartDir 'out'
$LogsDir       = Join-Path $QuickstartDir 'logs'

$RuntimeEnv        = Join-Path $ConfigDir 'runtime.env'
$RuntimeEnvExample = Join-Path $ConfigDir 'runtime.env.example'

function Get-Ts { (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ") }

function Write-Log {
    param([string]$Level, [string]$Message)
    $line = "[{0}][bootstrap][{1}] {2}" -f (Get-Ts), $Level, $Message
    Write-Host $line
    if ($script:LogFile) {
        Add-Content -Path $script:LogFile -Value $line
    }
}

function Fail {
    param([string]$Message, [int]$Code = 1)
    Write-Log 'ERROR' $Message
    exit $Code
}

function Test-PythonInterpreter {
    param([string]$Exe, [string[]]$Prefix = @())
    try {
        $argList = @() + $Prefix + @('--version')
        $output = & $Exe @argList 2>&1
        if ($LASTEXITCODE -ne 0) { return $false }
        $joined = ($output | Out-String).Trim()
        return ($joined -match '^Python\s+\d+\.\d+')
    } catch {
        return $false
    }
}

function Resolve-PythonExe {
    # Returns a hashtable @{ Exe = <string>; Prefix = <string[]> } so callers
    # can splat both an exe and any prefix args (e.g. 'py -3') without relying
    # on PowerShell's array-unwrapping return semantics.
    #
    # Order matters on Windows: `python3.exe` on PATH is often the Microsoft
    # Store launcher stub at WindowsApps\, which silently fails to run a real
    # interpreter. Try real `python` first, then `py -3`, then `python3`.
    $candidates = @(
        @{ Cmd = 'python';  Prefix = @() },
        @{ Cmd = 'py';      Prefix = @('-3') },
        @{ Cmd = 'python3'; Prefix = @() }
    )
    foreach ($c in $candidates) {
        $found = Get-Command $c.Cmd -ErrorAction SilentlyContinue
        if (-not $found) { continue }
        $exe = $found.Source
        if (-not $exe) { continue }
        # Skip the Microsoft Store launcher stub explicitly; even if it ran a
        # real Python, we don't want to surprise the user with a Store popup.
        if ($exe -match '\\WindowsApps\\') {
            Write-Log 'DEBUG' "skipping Store stub: $exe"
            continue
        }
        if (Test-PythonInterpreter -Exe $exe -Prefix $c.Prefix) {
            return @{ Exe = $exe; Prefix = $c.Prefix }
        }
        Write-Log 'DEBUG' "candidate '$($c.Cmd)' at '$exe' failed --version probe"
    }
    Fail "python interpreter not found on PATH (need python or py)" 8
}

function Invoke-Stage {
    param(
        [string]$Label,
        [string]$Exe,
        [string[]]$ArgList
    )
    Write-Log 'INFO'  "stage=$Label"
    Write-Log 'DEBUG' ("exec: {0} {1}" -f $Exe, ($ArgList -join ' '))
    if ($DryRun) {
        Write-Log 'INFO' "dry-run: skipped $Label"
        return
    }
    & $Exe @ArgList 2>&1 | ForEach-Object {
        $line = $_.ToString()
        Write-Host $line
        if ($script:LogFile) { Add-Content -Path $script:LogFile -Value $line }
    }
    if ($LASTEXITCODE -ne 0) {
        Fail "stage '$Label' failed (rc=$LASTEXITCODE)" $LASTEXITCODE
    }
}

function Import-RuntimeEnv {
    param([string]$Path)
    $overrides = @{}
    foreach ($name in @(
        'RUN_TRAINING','SMOKE_TEST_REQUIRED','CONFIRM_OFFLINE',
        'OFFLINE_ASSERT_MODE','OFFLINE_PROBE_HOST','OFFLINE_PROBE_URL',
        'MIN_TRAIN_SAMPLES','MIN_VAL_SAMPLES','BASE_MODEL_DIR','MIN_FREE_GB',
        'ANALYSIS_CHUNK_WORDS','ANALYSIS_CHUNK_OVERLAP_WORDS'
    )) {
        $val = [Environment]::GetEnvironmentVariable($name, 'Process')
        if ($null -ne $val -and $val -ne '') { $overrides[$name] = $val }
    }

    if (-not (Test-Path $Path)) {
        Write-Log 'INFO' "runtime.env not found; creating from example"
        Copy-Item -Path $RuntimeEnvExample -Destination $Path -Force
    }

    foreach ($raw in Get-Content -Path $Path) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith('#')) { continue }
        $eq = $line.IndexOf('=')
        if ($eq -lt 1) { continue }
        $k = $line.Substring(0, $eq).Trim()
        $v = $line.Substring($eq + 1).Trim()
        if (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'"))) {
            $v = $v.Substring(1, $v.Length - 2)
        }
        if (-not $overrides.ContainsKey($k)) {
            [Environment]::SetEnvironmentVariable($k, $v, 'Process')
        }
    }
    foreach ($k in $overrides.Keys) {
        [Environment]::SetEnvironmentVariable($k, $overrides[$k], 'Process')
    }
}

function Resolve-MaybeRelative {
    param([string]$Value)
    if ([System.IO.Path]::IsPathRooted($Value)) { return $Value }
    return (Join-Path $QuickstartDir $Value)
}

function Test-BoolTrue {
    param([string]$Value)
    if (-not $Value) { return $false }
    return @('true','1','yes') -contains $Value.ToLowerInvariant()
}

function Confirm-Offline {
    $mode = ([Environment]::GetEnvironmentVariable('CONFIRM_OFFLINE', 'Process'))
    if (-not $mode) { $mode = 'ASK' }
    if ($mode.ToUpperInvariant() -eq 'YES') {
        Write-Log 'INFO' "offline confirmation accepted via CONFIRM_OFFLINE=YES"
        return
    }
    if ($mode.ToUpperInvariant() -ne 'ASK') {
        Fail "invalid CONFIRM_OFFLINE value: $mode (expected ASK|YES)" 13
    }
    $answer = Read-Host -Prompt "`nDisconnect from the internet now, then type YES to continue"
    if ($answer.ToUpperInvariant() -ne 'YES') {
        Fail "offline confirmation not acknowledged" 14
    }
}

function Get-LineCount {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return 0 }
    return @(Get-Content -Path $Path | Where-Object { $_.Trim().Length -gt 0 }).Count
}

# ----------------------------------------------------------------------------

New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir  | Out-Null
$script:LogFile = Join-Path $LogsDir 'bootstrap.log'
"" | Out-File -FilePath $script:LogFile -Append -Encoding utf8

Write-Log 'INFO' "starting quickstart bootstrap (powershell)"
Write-Log 'INFO' "root_dir=$RootDir"
Write-Log 'INFO' "quickstart_dir=$QuickstartDir"
Write-Log 'INFO' "debug=$DebugMode dry_run=$DryRun"

Import-RuntimeEnv -Path $RuntimeEnv

$MinFreeGb     = [Environment]::GetEnvironmentVariable('MIN_FREE_GB', 'Process'); if (-not $MinFreeGb)     { $MinFreeGb = '20' }
$ProbeHost     = [Environment]::GetEnvironmentVariable('OFFLINE_PROBE_HOST', 'Process'); if (-not $ProbeHost)     { $ProbeHost = 'example.com' }
$ProbeUrl      = [Environment]::GetEnvironmentVariable('OFFLINE_PROBE_URL', 'Process'); if (-not $ProbeUrl)      { $ProbeUrl = 'https://example.com' }
$OfflineMode   = [Environment]::GetEnvironmentVariable('OFFLINE_ASSERT_MODE', 'Process'); if (-not $OfflineMode)   { $OfflineMode = 'strict' }
$ChunkWords    = [Environment]::GetEnvironmentVariable('ANALYSIS_CHUNK_WORDS', 'Process'); if (-not $ChunkWords)    { $ChunkWords = '1200' }
$ChunkOverlap  = [Environment]::GetEnvironmentVariable('ANALYSIS_CHUNK_OVERLAP_WORDS', 'Process'); if (-not $ChunkOverlap)  { $ChunkOverlap = '120' }
$BaseModelEnv  = [Environment]::GetEnvironmentVariable('BASE_MODEL_DIR', 'Process'); if (-not $BaseModelEnv)  { $BaseModelEnv = 'models/base' }
$BaseModelDir  = Resolve-MaybeRelative -Value $BaseModelEnv

Write-Log 'INFO' "input_dir=$InputDir"
Write-Log 'INFO' "out_dir=$OutDir"
Write-Log 'INFO' "logs_dir=$LogsDir"
Write-Log 'INFO' "base_model_dir=$BaseModelDir"
Write-Log 'INFO' "chunk_words=$ChunkWords chunk_overlap=$ChunkOverlap"

if (Test-Path $InputDir) {
    $listing = (Get-ChildItem -Force $InputDir | Select-Object -ExpandProperty Name) -join ' '
    Write-Log 'INFO' "input_dir_listing=$listing"
}

$PythonResolved = Resolve-PythonExe
$PyExe          = [string]$PythonResolved.Exe
$PyHead         = @()
if ($PythonResolved.Prefix) { $PyHead = @($PythonResolved.Prefix) }
Write-Log 'INFO' "python_exe=$PyExe python_prefix=$($PyHead -join ' ')"

$DebugArgs = @()
if ($DebugMode) { $DebugArgs += '--debug' }

# Preflight (skip offline check on first run; just verify env/binaries/disk)
$preflightArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'preflight_checks.py'),
    '--logs-dir',  $LogsDir,
    '--min-free-gb', $MinFreeGb,
    '--offline-assert-mode', 'none'
)
Invoke-Stage -Label 'preflight' -Exe $PyExe -ArgList $preflightArgs

$SmokeRequired = [Environment]::GetEnvironmentVariable('SMOKE_TEST_REQUIRED', 'Process')
if (-not $SmokeRequired) { $SmokeRequired = 'true' }
if ($SmokeRequired.ToLowerInvariant() -eq 'true') {
    $smokeArgs = @() + $PyHead + @(
        (Join-Path $ScriptsDir 'smoke_test_mocked.py'),
        '--scripts-dir', $ScriptsDir,
        '--logs-dir',    $LogsDir,
        '--out-dir',     $OutDir
    )
    Invoke-Stage -Label 'smoke-test' -Exe $PyExe -ArgList $smokeArgs

    $smokeConvos = Join-Path $OutDir 'smoke_conversations.jsonl'
    if (Test-Path $smokeConvos) {
        $cacheArgs = @() + $PyHead + @(
            (Join-Path $ScriptsDir 'make_redacted_cache.py'),
            '--conversations', $smokeConvos,
            '--out-cache',     (Join-Path $OutDir 'smoke_redacted_cache.json')
        )
        Invoke-Stage -Label 'cache-redacted-smoke' -Exe $PyExe -ArgList $cacheArgs
    }
} else {
    Write-Log 'INFO' "SMOKE_TEST_REQUIRED=false, skipping smoke test"
}

Confirm-Offline

$offlineArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'preflight_checks.py'),
    '--logs-dir', $LogsDir,
    '--min-free-gb', $MinFreeGb,
    '--offline-assert-mode', $OfflineMode,
    '--offline-probe-host', $ProbeHost,
    '--offline-probe-url',  $ProbeUrl,
    '--check-offline'
)
Invoke-Stage -Label 'offline-assert' -Exe $PyExe -ArgList $offlineArgs

$DbPath          = Join-Path $InputDir 'db.sqlite'
$ConfigPath      = Join-Path $InputDir 'config.json'
$KeyFilePath     = Join-Path $InputDir 'key.txt'
$RawPath         = Join-Path $OutDir 'raw_messages.jsonl'
$ConvoPath       = Join-Path $OutDir 'conversations.jsonl'
$TrainPath       = Join-Path $OutDir 'train.jsonl'
$ValPath         = Join-Path $OutDir 'val.jsonl'
$CachePath       = Join-Path $OutDir 'redacted_cache.json'
$RedactionReport = Join-Path $LogsDir 'redaction_report.json'
$ProfilePath     = Join-Path $ConfigDir 'profile.yaml'

Write-Log 'INFO' ("db_path={0} exists={1}" -f $DbPath, (Test-Path $DbPath))
Write-Log 'INFO' ("config_path={0} exists={1}" -f $ConfigPath, (Test-Path $ConfigPath))
Write-Log 'INFO' ("key_file_path={0} exists={1}" -f $KeyFilePath, (Test-Path $KeyFilePath))

if (-not (Test-Path $DbPath)) {
    Fail "required file missing: $DbPath (place input files under $InputDir)" 10
}
if (-not (Test-Path $ProfilePath)) {
    Fail "required file missing: $ProfilePath" 10
}
if (-not (Test-Path $KeyFilePath) -and -not (Test-Path $ConfigPath)) {
    Fail "missing key source: provide $KeyFilePath or legacy $ConfigPath" 17
}

$extractArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'extract_signal.py'),
    '--db', $DbPath,
    '--out', $RawPath
)
if (Test-Path $ConfigPath)  { $extractArgs += @('--config',   $ConfigPath) }
if (Test-Path $KeyFilePath) { $extractArgs += @('--key-file', $KeyFilePath) }
$extractArgs += $DebugArgs
Invoke-Stage -Label 'extract' -Exe $PyExe -ArgList $extractArgs

$redactArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'parse_and_redact.py'),
    '--raw-jsonl',         $RawPath,
    '--out-conversations', $ConvoPath,
    '--redaction-report',  $RedactionReport
) + $DebugArgs
Invoke-Stage -Label 'parse-redact' -Exe $PyExe -ArgList $redactArgs

$minWords = '5'
try {
    $minWordsScript = @"
import os, sys
from pathlib import Path
try:
    import yaml
except ImportError:
    print(5); sys.exit(0)
p = Path(os.environ['PROFILE_PATH'])
if not p.exists():
    print(5); sys.exit(0)
cfg = yaml.safe_load(p.read_text()) or {}
print((cfg.get('filters') or {}).get('min_words_per_target', 5))
"@
    [Environment]::SetEnvironmentVariable('PROFILE_PATH', $ProfilePath, 'Process')
    $minWordsArgs = @() + $PyHead + @('-c', $minWordsScript)
    $captured = & $PyExe @minWordsArgs 2>$null
    if ($LASTEXITCODE -eq 0 -and $captured) {
        $minWords = ($captured | Select-Object -Last 1).ToString().Trim()
    }
} catch {
    Write-Log 'DEBUG' "min_words probe failed: $_"
}

$prepareArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'prepare_training.py'),
    '--conversations', $ConvoPath,
    '--train-out',     $TrainPath,
    '--val-out',       $ValPath,
    '--min-words',     $minWords
) + $DebugArgs
Invoke-Stage -Label 'prepare-training' -Exe $PyExe -ArgList $prepareArgs

$cacheArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'make_redacted_cache.py'),
    '--conversations', $ConvoPath,
    '--out-cache',     $CachePath
)
Invoke-Stage -Label 'cache-redacted' -Exe $PyExe -ArgList $cacheArgs

$chunksArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'export_analysis_chunks.py'),
    '--conversations', $ConvoPath,
    '--chunks-jsonl',  (Join-Path $OutDir 'analysis_chunks.jsonl'),
    '--combined-txt',  (Join-Path $OutDir 'analysis_combined.txt'),
    '--chunk-words',   $ChunkWords,
    '--overlap-words', $ChunkOverlap
)
Invoke-Stage -Label 'analysis-chunks' -Exe $PyExe -ArgList $chunksArgs

$htmlArgs = @() + $PyHead + @(
    (Join-Path $ScriptsDir 'build_analysis_html.py'),
    '--conversations',     $ConvoPath,
    '--redaction-report',  $RedactionReport,
    '--out-html',          (Join-Path $OutDir 'analysis.html')
)
Invoke-Stage -Label 'analysis-html' -Exe $PyExe -ArgList $htmlArgs

$minTrain   = [Environment]::GetEnvironmentVariable('MIN_TRAIN_SAMPLES', 'Process'); if (-not $minTrain) { $minTrain = '100' }
$minVal     = [Environment]::GetEnvironmentVariable('MIN_VAL_SAMPLES', 'Process');   if (-not $minVal)   { $minVal   = '10' }
$trainLines = Get-LineCount -Path $TrainPath
$valLines   = Get-LineCount -Path $ValPath
Write-Log 'INFO' "sample-counts train=$trainLines val=$valLines"

$RunTraining = [Environment]::GetEnvironmentVariable('RUN_TRAINING', 'Process')
if (Test-BoolTrue $RunTraining) {
    if ($trainLines -lt [int]$minTrain) { Fail "train sample count below threshold ($minTrain)" 15 }
    if ($valLines   -lt [int]$minVal)   { Fail "val sample count below threshold ($minVal)" 16 }
    if (-not (Test-Path $BaseModelDir)) { Fail "base model dir missing: $BaseModelDir" 11 }
    if (-not (Get-ChildItem -Force $BaseModelDir | Select-Object -First 1)) {
        Fail "base model dir empty: $BaseModelDir" 12
    }

    if (-not (Get-Command 'llamafactory-cli' -ErrorAction SilentlyContinue)) {
        Fail "llamafactory-cli not found; install LLaMA-Factory before enabling RUN_TRAINING=true" 6
    }
    Write-Log 'INFO' "training stage skipped: invoke 'llamafactory-cli train <yaml>' manually with the prepared train/val files"
} else {
    if ($trainLines -lt [int]$minTrain -or $valLines -lt [int]$minVal) {
        Write-Log 'INFO' "training thresholds not met, but continuing because RUN_TRAINING=false"
    }
    Write-Log 'INFO' "RUN_TRAINING=false; skipping training stage"
}

Write-Log 'INFO' "bootstrap complete"
Write-Log 'INFO' "artifacts:"
foreach ($p in @(
    $RawPath, $ConvoPath, $TrainPath, $ValPath, $CachePath,
    (Join-Path $OutDir 'analysis_chunks.jsonl'),
    (Join-Path $OutDir 'analysis_combined.txt'),
    (Join-Path $OutDir 'analysis.html'),
    (Join-Path $LogsDir 'smoke_test_report.json'),
    (Join-Path $OutDir 'smoke_redacted_cache.json'),
    $RedactionReport
)) {
    Write-Log 'INFO' "- $p"
}
Write-Log 'INFO' "done: anonymized outputs ready for external model analysis"
