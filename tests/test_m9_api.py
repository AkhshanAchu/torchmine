from __future__ import annotations

import subprocess
import sys

import torchmine as tm

PUBLIC = """
Trainer Tracker History Callback EarlyStopping ModelCheckpoint schedulers plot_lr summary doctor
smoke_test overfit_one_batch grad_check check_init check_leakage loader_speed find_batch_size
check_shapes profile compare_models
inspect weight_stats dead_neurons spectral overfit_report calibration gradcam embeddings evaluate
data nn suggest_loss report compare seed_everything get_device to_device count_params freeze
unfreeze gpu_status notify set_verbosity __version__
""".split()


def test_public_api_resolves():
    for name in PUBLIC:
        assert getattr(tm, name) is not None, name
    assert callable(tm.inspect) and callable(tm.report)
    assert tm.__version__ == "0.3.0"


def test_import_is_lazy():
    code = (
        "import sys, torch, time; t=time.perf_counter(); import torchmine; "
        "dt=time.perf_counter()-t; heavy=[m for m in ('torchmine.data','torchmine.viz',"
        "'torchmine.inspection','torchmine.train','matplotlib','torchvision','rich') "
        "if m in sys.modules]; print(dt); print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    dt, heavy = out.stdout.strip().splitlines() + [""] * (2 - len(out.stdout.strip().splitlines()))
    assert heavy == "", heavy
    assert float(dt) < 0.3
