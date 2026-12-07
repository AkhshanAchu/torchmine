"""All user-facing output goes through here."""

from __future__ import annotations

import sys
from typing import Any

from torchmine._optional import has

_LEVELS = {"quiet": 0, "normal": 1, "debug": 2}
_verbosity = 1
_seen_warnings: set[str] = set()
_rich_console = None

ICONS = {"ok": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️"}


def set_verbosity(level: str) -> None:
    """Set global verbosity: "quiet", "normal" or "debug"."""
    global _verbosity
    if level not in _LEVELS:
        raise ValueError(f"verbosity must be one of {list(_LEVELS)}, got {level!r}")
    _verbosity = _LEVELS[level]


def get_verbosity() -> int:
    return _verbosity


def _console():
    global _rich_console
    if _rich_console is None and has("rich"):
        from rich.console import Console

        _rich_console = Console(highlight=False)
    return _rich_console


def _safe(text: str) -> str:
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        text.encode(enc)
        return text
    except (UnicodeEncodeError, LookupError):
        return text.encode(enc, errors="replace").decode(enc, errors="replace")


def echo(
    *parts: Any, level: str = "normal", style: str | None = None, verbose: bool = True
) -> None:
    """Print a line respecting global verbosity."""
    if not verbose or _verbosity < _LEVELS[level]:
        return
    text = " ".join(str(p) for p in parts)
    con = _console()
    if con is not None and style:
        con.print(text, style=style, markup=False)
    else:
        print(_safe(text), flush=True)


def debug(*parts: Any) -> None:
    echo(*parts, level="debug")


def status_line(
    status: str, name: str, message: str, fix: str | None = None, verbose: bool = True
) -> None:
    """Print `icon name — message → fix`."""
    line = f"{ICONS.get(status, '')} {name} — {message}"
    if fix and status != "ok":
        line += f" → {fix}"
    style = {"ok": "green", "warn": "yellow", "fail": "red"}.get(status)
    echo(line, style=style, verbose=verbose)


def warn(message: str, once: bool = True, verbose: bool = True) -> None:
    """Print a warning, deduplicated by default."""
    if once:
        if message in _seen_warnings:
            return
        _seen_warnings.add(message)
    echo(f"{ICONS['warn']} {message}", style="yellow", verbose=verbose)


def table(rows: list[dict], columns: list[str] | None = None, title: str | None = None) -> str:
    """Render rows as a fixed-width text table."""
    if not rows:
        return ""
    columns = columns or list(rows[0].keys())
    cells = [[_fmt(r.get(c, "")) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(columns)]
    lines = []
    if title:
        lines.append(title)
    lines.append("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    lines.append("  ".join("-" * w for w in widths))
    for row in cells:
        lines.append("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    return "\n".join(lines)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.4f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)
