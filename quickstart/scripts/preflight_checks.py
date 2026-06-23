#!/usr/bin/env python3
"""Preflight checks for NixOS quickstart."""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(stage: str, level: str, msg: str) -> None:
    print(f"[{ts()}][{stage}][{level}] {msg}")


def run(cmd: list[str], stage: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    log(stage, "DEBUG", f"exec: {' '.join(cmd)}")
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.stdout.strip():
        log(stage, "DEBUG", f"stdout: {proc.stdout.strip()}")
    if proc.stderr.strip():
        log(stage, "DEBUG", f"stderr: {proc.stderr.strip()}")
    if check and proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


IS_WINDOWS = os.name == "nt"


def has_default_route() -> bool:
    try:
        if IS_WINDOWS:
            proc = run(["route", "print", "0.0.0.0"], stage="offline-check", check=False)
            for line in proc.stdout.splitlines():
                stripped = line.strip()
                if stripped.startswith("0.0.0.0") and "0.0.0.0" in stripped[7:]:
                    return True
            return False
        proc = run(["ip", "route"], stage="offline-check", check=False)
        return any(line.startswith("default ") for line in proc.stdout.splitlines())
    except Exception:
        return True


def dns_resolves(host: str) -> bool:
    try:
        socket.gethostbyname(host)
        return True
    except OSError:
        return False


def http_reachable(url: str) -> bool:
    if shutil.which("curl") is not None:
        cmd = ["curl", "--max-time", "4", "--silent", "--show-error", "--head", url]
        proc = run(cmd, stage="offline-check", check=False)
        return proc.returncode == 0
    # Fallback for hosts without curl on PATH (typical on Windows without
    # curl.exe). Use urllib with a short timeout for a HEAD-equivalent fetch.
    try:
        import urllib.request

        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=4) as resp:
            return 200 <= resp.status < 500
    except Exception:
        return False


def write_env_snapshot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"timestamp_utc={ts()}")
    lines.append(f"python={sys.version.replace(chr(10), ' ')}")
    lines.append(f"cwd={Path.cwd()}")
    if IS_WINDOWS:
        lines.append(f"user={os.environ.get('USERNAME', '<unknown>')}")
        lines.append(f"platform=windows")
    else:
        lines.append(f"uid={os.getuid()}")
        lines.append(f"platform=posix")

    probe_cmds: list[list[str]] = [
        ["sqlcipher", "--version"],
        ["python", "--version"] if IS_WINDOWS else ["python3", "--version"],
        ["nvidia-smi"],
    ]
    if IS_WINDOWS:
        probe_cmds += [
            ["powershell", "-NoProfile", "-Command", "$PSVersionTable.PSVersion"],
            ["cmd", "/c", "ver"],
        ]
    else:
        probe_cmds += [
            ["nix", "--version"],
            ["uname", "-a"],
        ]

    for cmd in probe_cmds:
        try:
            proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
            out = (proc.stdout or proc.stderr or "").strip().replace("\n", " | ")
            lines.append(f"{' '.join(cmd)} => rc={proc.returncode} output={out}")
        except Exception as exc:
            lines.append(f"{' '.join(cmd)} => error={exc}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir", required=True)
    parser.add_argument("--min-free-gb", type=int, default=20)
    parser.add_argument("--offline-assert-mode", choices=["strict", "lan_only", "none"], default="strict")
    parser.add_argument("--offline-probe-host", default="example.com")
    parser.add_argument("--offline-probe-url", default="https://example.com")
    parser.add_argument("--check-offline", action="store_true")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    write_env_snapshot(logs_dir / "env_snapshot.txt")
    log("preflight", "INFO", "wrote env snapshot")

    if IS_WINDOWS:
        required_bins = ["python"]
    else:
        required_bins = ["nix", "python3", "jq", "ip", "curl"]
    missing = [b for b in required_bins if shutil.which(b) is None]
    if missing:
        log("preflight", "ERROR", f"missing binaries: {', '.join(missing)}")
        return 2

    # SQLCipher is satisfied by EITHER the `sqlcipher` CLI on PATH or the
    # `sqlcipher3` Python module (e.g. `pip install sqlcipher3-wheels`).
    cli_ok = shutil.which("sqlcipher") is not None
    py_ok = False
    try:
        import importlib

        importlib.import_module("sqlcipher3")
        py_ok = True
    except Exception:
        py_ok = False
    if not (cli_ok or py_ok):
        log(
            "preflight",
            "ERROR",
            "no SQLCipher backend available: install 'sqlcipher3-wheels' "
            "(pip install --user sqlcipher3-wheels) or put the 'sqlcipher' "
            "CLI on PATH",
        )
        return 6
    log("preflight", "INFO", f"sqlcipher_backends cli={cli_ok} python={py_ok}")

    usage = shutil.disk_usage(str(Path.cwd()))
    free_gb = usage.free / (1024 ** 3)
    log("preflight", "INFO", f"free disk: {free_gb:.2f} GiB")
    if free_gb < args.min_free_gb:
        log("preflight", "ERROR", f"free disk below threshold {args.min_free_gb} GiB")
        return 3

    if args.check_offline and args.offline_assert_mode != "none":
        route = has_default_route()
        dns_ok = dns_resolves(args.offline_probe_host)
        http_ok = http_reachable(args.offline_probe_url)
        log("offline-check", "INFO", f"default_route={route} dns_resolves={dns_ok} http_reachable={http_ok}")

        if args.offline_assert_mode == "strict":
            # Strict means no practical internet egress. A default route can still
            # exist on isolated LANs, so we gate on DNS/HTTP reachability.
            if dns_ok or http_ok:
                log("offline-check", "ERROR", "strict offline check failed (internet still reachable)")
                return 4
            if route:
                log("offline-check", "INFO", "default route exists but internet probes failed; treating as offline")
        elif args.offline_assert_mode == "lan_only":
            if dns_ok or http_ok:
                log("offline-check", "ERROR", "lan_only check failed: public HTTP still reachable")
                return 5

    log("preflight", "INFO", "all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
