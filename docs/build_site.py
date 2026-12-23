"""Build docs/site/index.html: a single-file HTML reference from docs/*.md and README.md."""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

import markdown
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import BashLexer, PythonLexer

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "site" / "index.html"

PAGES = [
    ("training", "Training"),
    ("checks", "Checks"),
    ("inspection", "Inspection"),
    ("data", "Data"),
    ("losses", "Losses"),
    ("activations", "Activations"),
    ("layers", "Layers"),
    ("visualization", "Visualization"),
    ("utilities", "Utilities"),
    ("faq", "FAQ"),
]

SAMPLE_OUTPUT = """\
torchmine doctor
✅ summary — 9,930 params (9,930 trainable), 0.0 MB weights, ~10.1 MB activations/batch
✅ smoke_test — forward+backward ok, loss=2.302, output (64, 10) float32
✅ grad_check — 6 params have healthy grads (max/min norm ratio 26.1)
✅ check_init — activation std 0.392 → 0.0493 across 7 layers
✅ loader_speed — 0.7 ms/batch, 12% of step time, 12042 samples/s
✅ check_leakage — no duplicates across 2 splits (2000, 400 samples checked)
✅ class_balance — imbalance ratio 1.2 across 10 classes
All checks passed.

epoch  train_loss  val_loss  train_acc  train_f1  val_acc  val_f1  lr      time
1      1.7402      0.6517    0.4320     0.4362    1.0000   1.0000  0.0030  0.2610
2      0.1171 ↓*   0.0108 ↓* 0.9990 ↑*  0.9990 ↑* 1.0000 =* 1.0000 =* 0.0014 ↓  0.2424
3      0.0039 ↓*   0.0034 ↓* 1.0000 ↑*  1.0000 ↑* 1.0000 =* 1.0000 =* 0.0000 ↓  0.2362
Test: test_loss=0.003601, test_acc=1, test_f1=1

== Update ratios ==
⚠️ 2 layers update fast (>0.01): features.3.weight, head.weight → lower lr or add warmup/clipping

== Overfitting ==
verdict: val loss still improving at the last epoch → train longer

== Calibration ==
ece: 0.0032
- well calibrated (ECE 0.003 ≤ 0.05)
report written to runs/2026-12-07_1755_mnist_like/report.html"""

FIGURES = [
    ("confusion.png", "Confusion matrix on the validation set"),
    ("reliability.png", "Reliability diagram (calibration)"),
]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def label_of(heading_html: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", heading_html))
    text = re.sub(r"\s*->.*$", "", text)
    while re.search(r"\([^()]*\)", text):
        text = re.sub(r"\([^()]*\)", "", text)
    text = re.sub(r"^tm\.", "", text.strip())
    return re.sub(r"\s+", " ", text).strip() or "section"


def highlight_code(body: str) -> str:
    def repl(m: re.Match) -> str:
        lang, code = m.group(1) or "", html.unescape(m.group(2))
        if lang in ("python", "py"):
            inner = highlight(code, PythonLexer(), HtmlFormatter(nowrap=True))
        elif lang in ("bash", "sh", "shell"):
            inner = highlight(code, BashLexer(), HtmlFormatter(nowrap=True))
        else:
            inner = html.escape(code)
        cls = ' class="term"' if not lang else ""
        return f'<div class="code"><pre{cls}><code>{inner.rstrip()}</code></pre></div>'

    pattern = r'<pre><code(?: class="language-([\w-]+)")?>(.*?)</code></pre>'
    return re.sub(pattern, repl, body, flags=re.S)


def render(md_text: str, page: str, nav: list, skip_h1: bool = True) -> str:
    md_text = re.sub(r"^- \[[^\]]+\]\(#[^)]+\)\s*$\n?", "", md_text, flags=re.M)
    md_text = re.sub(r"^---\s*$", "", md_text, flags=re.M)
    body = markdown.markdown(md_text, extensions=["fenced_code", "tables"])
    if skip_h1:
        body = re.sub(r"<h1>.*?</h1>", "", body, count=1, flags=re.S)
    seen: set[str] = set()
    anchors: dict[str, str] = {}

    def head(m: re.Match) -> str:
        level, inner = m.group(1), m.group(2)
        label = label_of(inner)
        ident = f"{page}-{slug(label)}"
        while ident in seen:
            ident += "-x"
        seen.add(ident)
        anchors[slug(label)] = ident
        nav.append((int(level), label, ident))
        return f'<h{level} id="{ident}">{inner}</h{level}>'

    body = re.sub(r"<h([23])>(.*?)</h\1>", head, body, flags=re.S)

    def link(m: re.Match) -> str:
        target = m.group(1)
        if target.startswith("#"):
            key = target[1:].replace("_", "-")
            return f'href="#{anchors.get(key, page)}"'
        doc = re.match(r"(?:docs/)?(\w+)\.md(?:#(.*))?$", target)
        if doc:
            sub = doc.group(2)
            return f'href="#{doc.group(1)}{"-" + slug(sub) if sub else ""}"'
        return f'href="{target}"'

    body = re.sub(r'href="([^"]+)"', link, body)
    body = re.sub(r"<table>", '<div class="scroll"><table>', body)
    body = re.sub(r"</table>", "</table></div>", body)
    return highlight_code(body)


def readme_section(name: str) -> str:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(rf"^## {re.escape(name)}\n(.*?)(?=^## |\Z)", text, flags=re.S | re.M)
    return m.group(1) if m else ""


def figures() -> str:
    runs = sorted((ROOT / "runs").glob("*mnist_like/plots"))
    if not runs:
        return ""
    out = []
    for name, caption in FIGURES:
        p = runs[-1] / name
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            out.append(
                f'<figure><img src="data:image/png;base64,{b64}" alt="{caption}">'
                f"<figcaption>{caption}</figcaption></figure>"
            )
    return f'<div class="figs">{"".join(out)}</div>' if out else ""


def start_page(nav: list) -> str:
    example = (ROOT / "examples" / "mnist_like_synthetic.py").read_text(encoding="utf-8")
    md = f"""
## Overview

You write normal PyTorch: your own `nn.Module`, any `torch.optim` optimizer, any loss, any
`DataLoader`. torchmine stands next to it and checks, tracks, plots and warns. Every feature is a
standalone function, so you can use one piece without adopting the rest. Nothing is wrapped:
`trainer.model is model`.

{readme_section("Philosophy")}

## Install

{readme_section("Install").split("Full documentation")[0]}

## Sample: train a classifier

The complete script below is `examples/mnist_like_synthetic.py`. It builds a synthetic 10-class
image dataset, checks the setup with `doctor`, trains for three epochs with warmup-cosine, EMA and
gradient clipping, tests, inspects the trained model, and writes an HTML report.

```python
{example.strip()}
```

### What it prints

```
{SAMPLE_OUTPUT}
```

<p class="note">Trimmed output of one CPU run on synthetic data. Timings will differ on your
machine.</p>

FIGURES_HERE

## Run folder layout

{readme_section("Run folder layout")}
"""
    body = render(md, "start", nav, skip_h1=False)
    return body.replace("<p>FIGURES_HERE</p>", figures())


def nav_html(groups: list) -> str:
    out = []
    for page, title, items in groups:
        links = "".join(
            f'<a href="#{i}" class="l{lv}">{html.escape(lb)}</a>' for lv, lb, i in items
        )
        out.append(f'<div class="grp"><a class="gt" href="#{page}">{title}</a>{links}</div>')
    return "".join(out)


def build() -> Path:
    groups, sections = [], []
    nav: list = []
    sections.append(
        '<section id="start"><h1>torchmine</h1><p class="lede">A supporter for plain PyTorch '
        "training. Not a framework. Reference for version 0.2.0.</p>"
        + start_page(nav)
        + "</section>"
    )
    groups.append(("start", "Getting started", nav))
    for page, title in PAGES:
        nav = []
        text = (DOCS / f"{page}.md").read_text(encoding="utf-8")
        h1 = re.search(r"^# (.+)$", text, flags=re.M)
        heading = h1.group(1) if h1 else title
        body = render(text, page, nav)
        sections.append(f'<section id="{page}"><h1>{html.escape(heading)}</h1>{body}</section>')
        groups.append((page, title, nav))
    template = (DOCS / "site_template.html").read_text(encoding="utf-8")
    page_html = template.replace("{{NAV}}", nav_html(groups)).replace(
        "{{CONTENT}}", "\n".join(sections)
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page_html, encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(build())
