"""inspect(): run every applicable post-training diagnostic."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch.nn as nn

from torchmine import _console
from torchmine._optional import has
from torchmine.inspection._common import Section, collect
from torchmine.inspection.calibration import calibration
from torchmine.inspection.evaluate import EvalResult, evaluate
from torchmine.inspection.neurons import dead_neurons
from torchmine.inspection.overfit import overfit_report
from torchmine.inspection.spectral import spectral
from torchmine.inspection.weights import update_ratio, weight_stats
from torchmine.utils.run_dir import write_json


@dataclass
class InspectReport:
    sections: dict[str, Any] = field(default_factory=dict)
    run_dir: Path | None = None

    def __getitem__(self, key: str) -> Any:
        return self.sections[key]

    @property
    def notes(self) -> list[str]:
        out = []
        for s in self.sections.values():
            out += getattr(s, "notes", [])
        return out

    def to_dict(self) -> dict:
        return {k: v.to_dict() for k, v in self.sections.items()}

    def __str__(self) -> str:
        return "\n\n".join(str(s) for s in self.sections.values())

    __repr__ = __str__


def inspect(
    model: nn.Module,
    dl: Any = None,
    init_state: dict | None = None,
    history: Any = None,
    num_classes: int | None = None,
    max_batches: int = 20,
    run_dir: str | os.PathLike | None = None,
    update_ratios: Any = None,
    classes: list | None = None,
    device: str = "auto",
    batch_fn: Callable | None = None,
    verbose: bool = True,
) -> InspectReport:
    """How well did the model learn? Writes `inspect.json` and plots when `run_dir` is given.

    `init_state`, `history` and `update_ratios` usually come from a Trainer
    (`trainer.init_state`, `trainer.history`, `trainer`)."""
    rep = InspectReport(run_dir=Path(run_dir) if run_dir else None)
    q = False
    rep.sections["weights"] = weight_stats(model, init_state, verbose=q)
    if update_ratios is not None:
        try:
            rep.sections["update_ratios"] = update_ratio(update_ratios, verbose=q)
        except (OSError, ValueError):
            pass
    rep.sections["spectral"] = spectral(model, verbose=q)
    if history is not None and len(history):
        rep.sections["overfit"] = overfit_report(history, verbose=q)
    if dl is not None:
        rep.sections["dead_neurons"] = dead_neurons(
            model, dl, max_batches=min(max_batches, 10), device=device, batch_fn=batch_fn, verbose=q
        )
        out = collect(model, dl, device, batch_fn, max_batches)
        if out["targets"] is not None and out["logits"].numel():
            ev = evaluate(
                model,
                num_classes=num_classes,
                classes=classes or getattr(getattr(dl, "dataset", None), "classes", None),
                logits=out["logits"],
                targets=out["targets"],
                verbose=q,
            )
            rep.sections["evaluation"] = ev
            if ev.task in ("multiclass", "binary"):
                rep.sections["calibration"] = calibration(
                    model, logits=out["logits"], targets=out["targets"], plots=False, verbose=q
                )
    if rep.run_dir is not None:
        _write(rep)
    _console.echo(str(rep), verbose=verbose)
    return rep


def _write(rep: InspectReport) -> None:
    rd = rep.run_dir
    rd.mkdir(parents=True, exist_ok=True)
    write_json(rd / "inspect.json", rep.to_dict())
    if not has("matplotlib"):
        return
    from torchmine.viz import plots

    pd = rd / "plots"
    w = rep.sections.get("weights")
    if isinstance(w, Section) and w.data.get("has_init"):
        plots.plot_weight_change(w.rows, save=pd / "weight_change.png")
    s = rep.sections.get("spectral")
    if isinstance(s, Section) and s.rows:
        plots.plot_spectral(s.rows, save=pd / "spectral.png")
    ev = rep.sections.get("evaluation")
    if isinstance(ev, EvalResult):
        if ev.confusion is not None:
            ev.plot_confusion(save=pd / "confusion.png")
        if ev.pr:
            ev.plot_pr(save=pd / "pr.png")
            ev.plot_roc(save=pd / "roc.png")
    c = rep.sections.get("calibration")
    if isinstance(c, Section):
        plots.plot_reliability(c.data["bins"], c.data["ece"], save=pd / "reliability.png")
