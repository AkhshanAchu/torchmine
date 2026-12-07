"""Live training dashboard: rich, tqdm, or plain prints."""

from __future__ import annotations

import math
import sys
import time
from collections import deque
from typing import Any

from torchmine import _console
from torchmine._optional import has

SPARK = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float], width: int = 50) -> str:
    vals = [v for v in list(values)[-width:] if v is not None and math.isfinite(v)]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    span = hi - lo or 1.0
    return "".join(SPARK[min(7, int((v - lo) / span * 7.999))] for v in vals)


def _in_notebook() -> bool:
    try:
        from IPython import get_ipython

        shell = get_ipython()
        return shell is not None and type(shell).__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


def _is_tty() -> bool:
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e4):
            return f"{v:.2e}"
        return f"{v:.4f}"
    return str(v)


class Dashboard:
    """Base dashboard: tracks epoch rows, best values and arrows; prints nothing."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.losses: deque = deque(maxlen=50)
        self.warnings: list[str] = []
        self.epochs = 0
        self.steps_per_epoch: int | None = None
        self.epoch = 0
        self.info: dict = {}

    def start(self, epochs: int, steps_per_epoch: int | None, start_epoch: int = 0) -> None:
        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.epoch = start_epoch

    def epoch_start(self, epoch: int) -> None:
        self.epoch = epoch

    def step(self, n: int = 1, **info: Any) -> None:
        self.info.update({k: v for k, v in info.items() if v is not None})
        if "loss" in info and info["loss"] is not None:
            self.losses.append(float(info["loss"]))

    def epoch_end(self, row: dict) -> None:
        self.rows.append(row)

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)
            _console.warn(message)

    def close(self) -> None: ...

    def row_cells(self, row: dict, keys: list[str]) -> list[str]:
        idx = next((i for i, r in enumerate(self.rows) if r is row), len(self.rows))
        prev = self.rows[idx - 1] if idx > 0 else None
        cells = []
        for k in keys:
            v = row.get(k)
            s = _fmt(v) if v is not None else "-"
            if (
                prev is not None
                and isinstance(v, (int, float))
                and isinstance(prev.get(k), (int, float))
                and k not in ("epoch", "time")
            ):
                s += " ↑" if v > prev[k] else (" ↓" if v < prev[k] else " =")
            cells.append(s)
        return cells

    def is_best(self, key: str, value: Any) -> bool:
        from torchmine.train.history import infer_mode

        if not isinstance(value, (int, float)) or key in ("epoch", "time", "lr"):
            return False
        vals = [r.get(key) for r in self.rows if isinstance(r.get(key), (int, float))]
        if not vals:
            return False
        return value == (min(vals) if infer_mode(key) == "min" else max(vals))

    @staticmethod
    def columns(row: dict) -> list[str]:
        order = ["epoch", "train_loss", "val_loss"]
        keys = [k for k in order if k in row]
        keys += [k for k in row if k not in keys and k not in ("time", "lr")]
        keys += [k for k in ("lr", "time") if k in row]
        return keys


class PlainDashboard(Dashboard):
    def __init__(self) -> None:
        super().__init__()
        self._header_done = False
        self._last_print = 0.0

    def epoch_start(self, epoch: int) -> None:
        super().epoch_start(epoch)
        _console.echo(f"Epoch {epoch + 1}/{self.epochs}")

    def epoch_end(self, row: dict) -> None:
        super().epoch_end(row)
        keys = self.columns(row)
        cells = self.row_cells(row, keys)
        widths = [max(len(k), len(c)) + 2 for k, c in zip(keys, cells)]
        if not self._header_done:
            _console.echo("".join(k.ljust(w) for k, w in zip(keys, widths)))
            self._header_done = True
        marks = ["*" if len(self.rows) > 1 and self.is_best(k, row.get(k)) else "" for k in keys]
        _console.echo("".join((c + m).ljust(w) for c, m, w in zip(cells, marks, widths)))


class TqdmDashboard(PlainDashboard):
    def __init__(self, notebook: bool = False) -> None:
        super().__init__()
        if notebook:
            from tqdm.auto import tqdm
        else:
            from tqdm import tqdm
        self._tqdm = tqdm
        self.bar = None

    def epoch_start(self, epoch: int) -> None:
        Dashboard.epoch_start(self, epoch)
        self.bar = self._tqdm(
            total=self.steps_per_epoch,
            desc=f"Epoch {epoch + 1}/{self.epochs}",
            leave=False,
            dynamic_ncols=True,
            file=sys.stdout,
        )

    def step(self, n: int = 1, **info: Any) -> None:
        super().step(n, **info)
        if self.bar is None:
            return
        self.bar.update(n)
        post = {}
        for k in ("loss", "lr", "grad_norm", "samples_s"):
            if self.info.get(k) is not None:
                post[k] = _fmt(self.info[k])
        self.bar.set_postfix(post, refresh=False)

    def epoch_end(self, row: dict) -> None:
        if self.bar is not None:
            self.bar.close()
            self.bar = None
        super().epoch_end(row)

    def warn(self, message: str) -> None:
        if message in self.warnings:
            return
        self.warnings.append(message)
        if self.bar is not None:
            self.bar.write(f"{_console.ICONS['warn']} {message}")
        else:
            _console.warn(message)

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()
            self.bar = None


class RichDashboard(Dashboard):
    def __init__(self) -> None:
        super().__init__()
        from rich.console import Console
        from rich.live import Live

        self.console = Console()
        self.live = Live(self, console=self.console, refresh_per_second=4, transient=False)
        self.step_i = 0
        self.t_epoch = time.time()
        self._started = False

    def start(self, epochs: int, steps_per_epoch: int | None, start_epoch: int = 0) -> None:
        super().start(epochs, steps_per_epoch, start_epoch)
        if not self._started:
            self.live.start()
            self._started = True

    def epoch_start(self, epoch: int) -> None:
        super().epoch_start(epoch)
        self.step_i = 0
        self.t_epoch = time.time()

    def step(self, n: int = 1, **info: Any) -> None:
        super().step(n, **info)
        self.step_i += n

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def close(self) -> None:
        if self._started:
            self.live.refresh()
            self.live.stop()
            self._started = False
        for w in self.warnings:
            _console.debug(f"warning: {w}")

    def __rich__(self):
        from rich.console import Group
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        parts = []
        if self.rows:
            keys = self.columns(self.rows[-1])
            t = Table(box=None, header_style="bold")
            for k in keys:
                t.add_column(k, justify="right")
            for i, row in enumerate(self.rows):
                prev = self.rows[i - 1] if i else None
                cells = []
                for k in keys:
                    v = row.get(k)
                    s = _fmt(v) if v is not None else "-"
                    if (
                        prev is not None
                        and isinstance(v, (int, float))
                        and isinstance(prev.get(k), (int, float))
                        and k not in ("epoch", "time")
                    ):
                        s += " ↑" if v > prev[k] else (" ↓" if v < prev[k] else " =")
                    style = "green" if self.is_best(k, v) and len(self.rows) > 1 else ""
                    cells.append(Text(s, style=style))
                t.add_row(*cells)
            parts.append(t)
        total = self.steps_per_epoch
        elapsed = time.time() - self.t_epoch
        frac = self.step_i / total if total else 0
        bar_w = 30
        filled = int(bar_w * min(1.0, frac))
        eta = (elapsed / frac - elapsed) if frac > 0 else 0
        bar = "█" * filled + "░" * (bar_w - filled)
        it_s = self.step_i / elapsed if elapsed > 0 else 0
        line = (
            f"Epoch {self.epoch + 1}/{self.epochs}  {bar}  {self.step_i}/{total or '?'}  "
            f"ETA {eta:5.0f}s  {it_s:.1f} it/s"
        )
        info = []
        for k in ("loss", "lr", "grad_norm", "samples_s", "gpu"):
            if self.info.get(k) is not None:
                info.append(f"{k}={_fmt(self.info[k])}")
        spark = sparkline(list(self.losses))
        body = [Text(line), Text("  ".join(info))]
        if spark:
            body.append(Text(f"loss {spark}", style="cyan"))
        parts.append(Panel(Group(*body), title="torchmine", expand=False))
        if self.warnings:
            parts.append(
                Panel(
                    Text("\n".join(self.warnings[-5:]), style="yellow"),
                    title="warnings",
                    expand=False,
                )
            )
        return Group(*parts)


def make_dashboard(mode: Any = "auto") -> Dashboard:
    """ "auto" → rich on a TTY, tqdm otherwise; also "rich", "tqdm", "plain", "off"."""
    if mode in (False, None, "off", "none") or _console.get_verbosity() == 0:
        return Dashboard()
    if isinstance(mode, Dashboard):
        return mode
    nb = _in_notebook()
    if mode == "auto":
        if has("rich") and _is_tty() and not nb:
            mode = "rich"
        elif has("tqdm"):
            mode = "tqdm"
        else:
            mode = "plain"
    if mode == "rich":
        if not has("rich"):
            _console.warn("rich not installed; using tqdm dashboard. pip install torchmine[rich]")
            return TqdmDashboard(nb)
        return RichDashboard()
    if mode == "tqdm":
        return TqdmDashboard(nb)
    if mode == "plain":
        return PlainDashboard()
    raise ValueError(f"unknown dashboard {mode!r}")
