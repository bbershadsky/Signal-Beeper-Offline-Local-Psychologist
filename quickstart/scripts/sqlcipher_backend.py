"""Cross-platform SQLCipher access layer.

Exposes a tiny backend abstraction so the quickstart scripts can talk to a
SQLCipher database through either:

  * the ``sqlcipher3`` (or ``sqlcipher3-wheels``) Python C-extension, or
  * the legacy ``sqlcipher`` command-line tool.

The Python backend is preferred when importable. The CLI backend is kept as a
fallback for environments (NixOS, the airgapped target) where the CLI is the
only thing available. Both backends accept the same hex-encoded SQLCipher key
and the same compatibility level (3 or 4, or ``None`` for defaults).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Iterator, Optional

try:  # pragma: no cover - optional dep, tested at runtime
    import sqlcipher3 as _sqlcipher3  # type: ignore

    _PY_BACKEND_AVAILABLE = True
except Exception:  # pragma: no cover
    _sqlcipher3 = None  # type: ignore
    _PY_BACKEND_AVAILABLE = False


class SqlCipherError(RuntimeError):
    pass


class SqlCipherBackend:
    """Abstract interface; each method raises :class:`SqlCipherError` on failure."""

    name: str = "abstract"

    def execute(self, sql: str, params: Iterable = ()) -> list[tuple]:
        raise NotImplementedError

    def iter_rows(self, sql: str, params: Iterable = ()) -> Iterator[tuple]:
        raise NotImplementedError

    def executescript(self, sql_script: str) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class PySqlCipherBackend(SqlCipherBackend):
    name = "py-sqlcipher3"

    def __init__(self, db_path: Path, key_hex: Optional[str], compat: Optional[int]):
        if _sqlcipher3 is None:
            raise SqlCipherError("sqlcipher3 module not importable")
        self._con = _sqlcipher3.connect(str(db_path))
        cur = self._con.cursor()
        if key_hex is not None:
            # Use the hex literal form so the key is interpreted as raw bytes.
            cur.execute(f"PRAGMA key = \"x'{key_hex}'\";")
        if compat is not None:
            cur.execute(f"PRAGMA cipher_compatibility = {int(compat)};")
        cur.close()

    def execute(self, sql: str, params: Iterable = ()) -> list[tuple]:
        cur = self._con.cursor()
        try:
            cur.execute(sql, tuple(params))
            return cur.fetchall()
        finally:
            cur.close()

    def iter_rows(self, sql: str, params: Iterable = ()) -> Iterator[tuple]:
        cur = self._con.cursor()
        try:
            cur.execute(sql, tuple(params))
            while True:
                batch = cur.fetchmany(500)
                if not batch:
                    return
                for row in batch:
                    yield row
        finally:
            cur.close()

    def executescript(self, sql_script: str) -> None:
        cur = self._con.cursor()
        try:
            cur.executescript(sql_script)
            self._con.commit()
        finally:
            cur.close()

    def close(self) -> None:
        try:
            self._con.close()
        except Exception:
            pass


class CliSqlCipherBackend(SqlCipherBackend):
    """Drives the ``sqlcipher`` CLI by re-issuing pragmas with each invocation.

    Each SQL execution forks a fresh process, so PRAGMAs must be prepended every
    time. Output is parsed from ``-list -noheader`` mode using a custom
    separator that won't appear in JSON payloads.
    """

    name = "cli-sqlcipher"
    _SEPARATOR = "\x1f"  # ASCII unit separator; absent from JSON output.

    def __init__(self, db_path: Path, key_hex: Optional[str], compat: Optional[int]):
        if shutil.which("sqlcipher") is None:
            raise SqlCipherError("sqlcipher CLI not found on PATH")
        self._db = db_path
        self._key_hex = key_hex
        self._compat = compat

    def _pragma_prefix(self) -> str:
        parts: list[str] = []
        if self._key_hex is not None:
            parts.append(f"PRAGMA key = \"x'{self._key_hex}'\";")
        if self._compat is not None:
            parts.append(f"PRAGMA cipher_compatibility = {int(self._compat)};")
        return "".join(parts)

    def _run(self, sql: str) -> subprocess.CompletedProcess[str]:
        cmd = [
            "sqlcipher",
            "-list",
            "-noheader",
            "-separator",
            self._SEPARATOR,
            str(self._db),
            self._pragma_prefix() + sql,
        ]
        return subprocess.run(cmd, text=True, capture_output=True, check=False)

    def execute(self, sql: str, params: Iterable = ()) -> list[tuple]:
        if tuple(params):
            raise SqlCipherError("CLI backend does not support parameterized queries")
        proc = self._run(sql)
        if proc.returncode != 0:
            raise SqlCipherError(
                f"sqlcipher CLI failed rc={proc.returncode} "
                f"stderr={(proc.stderr or '').strip()[:300]}"
            )
        rows: list[tuple] = []
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            if line.strip() == "ok":
                continue
            rows.append(tuple(line.split(self._SEPARATOR)))
        return rows

    def iter_rows(self, sql: str, params: Iterable = ()) -> Iterator[tuple]:
        for row in self.execute(sql, params):
            yield row

    def executescript(self, sql_script: str) -> None:
        proc = self._run(sql_script)
        if proc.returncode != 0:
            raise SqlCipherError(
                f"sqlcipher CLI failed rc={proc.returncode} "
                f"stderr={(proc.stderr or '').strip()[:300]}"
            )


def python_backend_available() -> bool:
    return _PY_BACKEND_AVAILABLE


def cli_backend_available() -> bool:
    return shutil.which("sqlcipher") is not None


def open_backend(
    db_path: Path,
    key_hex: Optional[str],
    compat: Optional[int],
    prefer: Optional[str] = None,
) -> SqlCipherBackend:
    """Open a backend.

    ``prefer`` may be ``"python"``, ``"cli"``, or ``None`` (auto). The default
    auto path tries Python first since it sidesteps the lack of a sqlcipher.exe
    on Windows hosts.
    """
    order: list[str]
    if prefer == "python":
        order = ["python", "cli"]
    elif prefer == "cli":
        order = ["cli", "python"]
    else:
        order = ["python", "cli"]

    last_err: Optional[Exception] = None
    for backend in order:
        try:
            if backend == "python" and python_backend_available():
                return PySqlCipherBackend(db_path, key_hex, compat)
            if backend == "cli" and cli_backend_available():
                return CliSqlCipherBackend(db_path, key_hex, compat)
        except Exception as exc:  # pragma: no cover - tested at runtime
            last_err = exc

    detail = f" (last_error={last_err})" if last_err else ""
    raise SqlCipherError(
        "no SQLCipher backend available: install the 'sqlcipher3-wheels' "
        "Python package or put the 'sqlcipher' CLI on PATH" + detail
    )
