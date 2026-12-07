"""doctor: run every pre-training check."""

from __future__ import annotations

from typing import Any, Callable

import torch.nn as nn

from torchmine import _console
from torchmine.check.grads import grad_check
from torchmine.check.init import check_init
from torchmine.check.leakage import check_leakage
from torchmine.check.loader import loader_speed
from torchmine.check.result import CheckResult, DoctorReport
from torchmine.check.smoke import overfit_one_batch, smoke_test
from torchmine.check.summary import summary
from torchmine.utils.batch import unpack


def doctor(
    model: nn.Module,
    train_dl: Any,
    loss_fn: Callable | None,
    val_dl: Any = None,
    test_dl: Any = None,
    optimizer: Any = None,
    quick: bool = False,
    batch_fn: Callable | None = None,
    run_dir: Any = None,
    verbose: bool = True,
) -> DoctorReport:
    """Summary, smoke test, gradients, init, overfit-one-batch, loader speed, leakage, balance.

    Args:
        run_dir: if given, writes `doctor.json` there so `report()` includes the results.
    """
    report = DoctorReport()
    _console.echo("torchmine doctor", style="bold", verbose=verbose)
    batch = next(iter(train_dl))

    def add(r: CheckResult) -> CheckResult:
        report.results.append(r)
        return r

    try:
        inputs, _, _ = unpack(batch, batch_fn, None)
        s = summary(model, input_data=inputs, verbose=False)
        add(
            CheckResult(
                "summary",
                "ok",
                f"{s.total_params:,} params "
                f"({s.trainable_params:,} trainable), {s.param_mb:.1f} MB weights, "
                f"~{s.activation_mb:.1f} MB activations/batch",
                None,
                s.to_dict(),
            ).print(verbose)
        )
    except Exception as e:
        add(
            CheckResult(
                "summary",
                "warn",
                f"summary failed: {type(e).__name__}",
                "the smoke test below shows the real error",
            ).print(verbose)
        )

    smoke = add(smoke_test(model, batch, loss_fn, optimizer, batch_fn=batch_fn, verbose=verbose))
    if smoke.status != "fail":
        add(grad_check(model, batch, loss_fn, batch_fn=batch_fn, verbose=verbose))
        add(check_init(model, batch, batch_fn=batch_fn, verbose=verbose))
        if not quick:
            add(overfit_one_batch(model, batch, loss_fn, batch_fn=batch_fn, verbose=verbose))
    add(
        loader_speed(
            train_dl,
            model if smoke.status != "fail" else None,
            batches=5 if quick else 20,
            loss_fn=loss_fn,
            batch_fn=batch_fn,
            verbose=verbose,
        )
    )
    dsets = [getattr(dl, "dataset", None) for dl in (train_dl, val_dl, test_dl) if dl is not None]
    if len(dsets) >= 2 and all(d is not None for d in dsets):
        names = [
            n
            for n, dl in zip(("train", "val", "test"), (train_dl, val_dl, test_dl))
            if dl is not None
        ]
        add(
            check_leakage(
                *dsets, names=names, max_samples=2000 if quick else 20000, verbose=verbose
            )
        )
    if dsets and dsets[0] is not None:
        bal = _balance(dsets[0], verbose)
        if bal is not None:
            add(bal)
    _console.echo("\n" + repr(report), verbose=verbose)
    if run_dir is not None:
        from pathlib import Path

        from torchmine.utils.run_dir import write_json

        d = report.to_dict()
        for r in d["results"]:
            r["data"] = {
                k: v
                for k, v in r["data"].items()
                if k in ("loss", "initial", "final", "data_fraction", "ratio")
            }
        write_json(Path(run_dir) / "doctor.json", d)
    return report


def _balance(ds: Any, verbose: bool) -> CheckResult | None:
    try:
        from torchmine.data.stats import describe

        stats = describe(ds, max_samples=5000, plots=False, verbose=False)
    except Exception:
        return None
    if not stats.class_counts:
        return None
    ratio = stats.imbalance_ratio
    if ratio is None:
        return None
    if ratio > 3:
        return CheckResult(
            "class_balance",
            "warn",
            f"imbalance ratio {ratio:.1f} ({len(stats.class_counts)} classes)",
            "see tm.suggest_loss(dataset) and tm.data.class_weights(dataset)",
            {"counts": stats.class_counts},
        ).print(verbose)
    return CheckResult(
        "class_balance",
        "ok",
        f"imbalance ratio {ratio:.1f} across {len(stats.class_counts)} classes",
        None,
        {"counts": stats.class_counts},
    ).print(verbose)
