"""Self-contained HTML report for a run folder."""

from __future__ import annotations

import base64
import html
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from torchmine import _console
from torchmine._optional import has

CSS = """
:root { color-scheme: light; --surface:#ffffff; --plane:#f9f9f9; --ink:#191919;
  --ink2:#666666; --grid:#e7e7e7; --axis:#c2c2c2; --good:#006c10; --warn:#8a5a00;
  --bad:#dc3c3d; --border:rgba(11,11,11,0.10); }
* { box-sizing: border-box; }
body { margin:0; background:var(--plane); color:var(--ink);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 32px 24px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 16px; margin: 0 0 12px; }
.sub { color: var(--ink2); margin-bottom: 24px; }
section { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 20px; margin-bottom: 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }
.tile { border: 1px solid var(--border); border-radius: 6px; padding: 12px; }
.tile .k { color: var(--ink2); font-size: 12px; }
.tile .v { font-size: 20px; font-weight: 600; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--grid);
  vertical-align: top; }
th { color: var(--ink2); font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
img { max-width: 100%; height: auto; display: block; margin: 8px 0; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; }
.ok { color: var(--good); } .warn { color: var(--warn); } .fail { color: var(--bad); }
ul { margin: 0; padding-left: 20px; }
details summary { cursor: pointer; color: var(--ink2); }
pre { white-space: pre-wrap; font-size: 12px; background: var(--plane); padding: 8px;
  border-radius: 4px; }
"""

ICON = {"ok": "✔ ok", "warn": "▲ warn", "fail": "✖ fail"}


def _read_json(p: Path) -> Any:
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _e(v: Any) -> str:
    return html.escape(str(v), quote=True)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3e}"
        return f"{v:.4f}"
    if isinstance(v, (list, dict)):
        s = json.dumps(v)
        return s if len(s) < 120 else s[:117] + "…"
    return str(v)


def _table(rows: list[dict], cols: list[str] | None = None, limit: int = 200) -> str:
    if not rows:
        return "<p class='sub'>none</p>"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    head = "".join(f"<th>{_e(c)}</th>" for c in cols)
    body = []
    for r in rows[:limit]:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cls = " class='num'" if isinstance(v, (int, float)) and not isinstance(v, bool) else ""
            cells.append(f"<td{cls}>{_e(_fmt(v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    more = f"<p class='sub'>… {len(rows) - limit} more rows</p>" if len(rows) > limit else ""
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>{more}"


def _kv(d: dict) -> str:
    return _table([{"key": k, "value": v} for k, v in d.items()])


def _img_b64(data: bytes, alt: str) -> str:
    return f"<img alt='{_e(alt)}' src='data:image/png;base64,{base64.b64encode(data).decode()}'>"


def _fig(fig: Any, alt: str) -> str:
    from torchmine.viz.plots import fig_to_base64

    return f"<img alt='{_e(alt)}' src='data:image/png;base64,{fig_to_base64(fig)}'>"


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for i, item in enumerate(v[:4]):
                out.update(_flatten(item, f"{key}[{i}]."))
        else:
            out[key] = v
    return out


def report(
    run_dir: str | os.PathLike, out: str | os.PathLike | None = None, verbose: bool = True
) -> Path:
    """Build `report.html` (images inlined as base64, no external assets) from a run folder."""
    rd = Path(run_dir)
    if not rd.is_dir():
        raise FileNotFoundError(f"run folder not found: {rd}")
    from torchmine.train.history import History

    cfg = _read_json(rd / "config.json") or {}
    env = _read_json(rd / "env.json") or {}
    meta = _read_json(rd / "train_meta.json") or {}
    test = _read_json(rd / "test_results.json")
    insp = _read_json(rd / "inspect.json")
    doc = _read_json(rd / "doctor.json")
    dstats = _read_json(rd / "data_stats.json")
    ratios = _read_json(rd / "update_ratios.json")
    hist = History.from_csv(rd / "history.csv") if (rd / "history.csv").exists() else History()
    plots_ok = has("matplotlib")
    parts: list[str] = []

    monitor = meta.get("monitor") or ("val_loss" if "val_loss" in hist.keys else "train_loss")
    best = hist.best(monitor) if hist else None
    tiles = [
        ("epochs", len(hist)),
        ("steps", meta.get("global_step", "–")),
        (f"best {monitor}", _fmt(best[monitor]) if best else "–"),
        ("best epoch", best.get("epoch") if best else "–"),
        ("train time", f"{sum(r.get('time', 0) or 0 for r in hist) / 60:.1f} min"),
        ("params", f"{cfg.get('params', 0):,}" if cfg.get("params") else "–"),
    ]
    if test:
        tiles += [(k, _fmt(v)) for k, v in list(test.items())[:3]]
    parts.append(
        "<section><h2>Summary</h2><div class='tiles'>"
        + "".join(
            f"<div class='tile'><div class='k'>{_e(k)}</div><div class='v'>{_e(v)}</div></div>"
            for k, v in tiles
        )
        + "</div></section>"
    )

    if hist:
        body = ""
        if plots_ok:
            from torchmine.viz.plots import plot_history, plot_lr_curve

            body += _fig(plot_history(hist), "loss and metric curves")
            lrs = [r.get("lr") for r in hist if isinstance(r.get("lr"), (int, float))]
            if len(lrs) > 1:
                body += _fig(plot_lr_curve([[v] for v in lrs]), "learning rate per epoch")
        body += "<details><summary>History table</summary>" + _table(list(hist)) + "</details>"
        parts.append(f"<section><h2>Curves</h2>{body}</section>")

    gn = meta.get("grad_norms") or []
    if (gn or ratios) and plots_ok:
        from torchmine.viz.plots import SERIES, _figure

        body = "<div class='grid2'>"
        if gn:
            fig, ax = _figure(5.4, 3.2)
            ax.plot([g[0] for g in gn], [g[1] for g in gn], color=SERIES[0], lw=2)
            ax.set_title("Gradient norm (pre-clip)")
            ax.set_xlabel("step")
            body += _fig(fig, "gradient norm per logged step")
        if ratios:
            meds = []
            for name, vals in ratios.items():
                if vals:
                    s = sorted(vals)
                    meds.append({"layer": name, "median_update_ratio": s[len(s) // 2]})
            body += (
                "<div><p class='sub'>Update ratio ‖Δw‖/‖w‖ per layer (healthy ≈ 1e-4…1e-2)"
                "</p>" + _table(meds, limit=40) + "</div>"
            )
        parts.append(f"<section><h2>Optimization</h2>{body}</div></section>")

    if dstats:
        body = ""
        cc = dstats.get("class_counts") or {}
        if cc and plots_ok:
            from torchmine.viz.plots import plot_class_counts

            body += _fig(plot_class_counts(cc), "samples per class")
        flat = {
            k: v
            for k, v in _flatten(
                {kk: vv for kk, vv in dstats.items() if kk != "class_counts"}
            ).items()
            if v not in (None, [], {})
        }
        body += _kv(flat)
        parts.append(f"<section><h2>Data</h2>{body}</section>")

    if doc:
        rows = [
            {
                "status": ICON.get(r["status"], r["status"]),
                "check": r["name"],
                "message": r["message"],
                "fix": r.get("fix") or "",
            }
            for r in doc["results"]
        ]
        parts.append(
            f"<section><h2>Checks (doctor: {_e(doc.get('verdict'))})</h2>"
            + _table(rows)
            + "</section>"
        )

    if insp:
        body = ""
        notes = [n for s in insp.values() if isinstance(s, dict) for n in s.get("notes", [])]
        if notes:
            body += "<ul>" + "".join(f"<li>{_e(n)}</li>" for n in notes) + "</ul>"
        ev = insp.get("evaluation") or {}
        if ev.get("metrics"):
            body += "<h2>Evaluation</h2>" + _kv(ev["metrics"])
        if ev.get("per_class"):
            body += (
                "<details><summary>Per-class metrics</summary>"
                + _table(ev["per_class"])
                + "</details>"
            )
        if ev.get("worst"):
            body += (
                "<details><summary>Worst samples (by loss)</summary>"
                + _table(ev["worst"])
                + "</details>"
            )
        for key in ("weights", "spectral", "dead_neurons", "update_ratios"):
            s = insp.get(key)
            if isinstance(s, dict) and s.get("rows"):
                body += (
                    f"<details><summary>{_e(s.get('title', key))}</summary>"
                    + _table(s["rows"])
                    + "</details>"
                )
        parts.append(f"<section><h2>Inspection</h2>{body}</section>")

    pngs = sorted((rd / "plots").glob("*.png")) if (rd / "plots").is_dir() else []
    if pngs:
        imgs = "".join(
            f"<div><p class='sub'>{_e(p.stem.replace('_', ' '))}</p>"
            f"{_img_b64(p.read_bytes(), p.stem)}</div>"
            for p in pngs
        )
        parts.append(f"<section><h2>Plots</h2><div class='grid2'>{imgs}</div></section>")

    if test:
        parts.append("<section><h2>Test results</h2>" + _kv(test) + "</section>")
    warnings = meta.get("warnings") or []
    if warnings or meta.get("nan_events"):
        items = "".join(f"<li>{_e(w)}</li>" for w in warnings)
        extra = (
            f"<p class='sub'>non-finite events: {meta.get('nan_events', 0)}, rollbacks: "
            f"{meta.get('rollbacks', 0)}</p>"
        )
        parts.append(f"<section><h2>Warnings</h2>{extra}<ul>{items}</ul></section>")
    if cfg:
        parts.append("<section><h2>Config</h2>" + _kv(_flatten(cfg)) + "</section>")
    if env:
        parts.append("<section><h2>Environment</h2>" + _kv(_flatten(env)) + "</section>")

    title = f"torchmine report — {rd.name}"
    doc_html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_e(title)}</title><style>{CSS}</style></head><body><main>"
        f"<h1>{_e(rd.name)}</h1><div class='sub'>torchmine report · generated "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M')} · model {_e(cfg.get('model', '?'))}</div>"
        + "".join(parts)
        + "</main></body></html>"
    )
    path = Path(out) if out else rd / "report.html"
    path.write_text(doc_html, encoding="utf-8")
    _console.echo(f"report written to {path}", verbose=verbose)
    return path
