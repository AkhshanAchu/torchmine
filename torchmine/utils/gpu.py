"""GPU status."""

from __future__ import annotations

import torch

from torchmine._optional import has


def gpu_status() -> list[dict]:
    """Per-GPU name, util %, memory used/total (MB) and temperature. Empty list without CUDA."""
    if not torch.cuda.is_available():
        return []
    out = []
    if has("pynvml"):
        try:
            import pynvml

            pynvml.nvmlInit()
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                name = pynvml.nvmlDeviceGetName(h)
                out.append(
                    {
                        "index": i,
                        "name": name.decode() if isinstance(name, bytes) else name,
                        "util": pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
                        "mem_used_mb": mem.used / 2**20,
                        "mem_total_mb": mem.total / 2**20,
                        "temp_c": pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                    }
                )
            return out
        except Exception:
            out = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        out.append(
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "util": None,
                "mem_used_mb": (total - free) / 2**20,
                "mem_total_mb": total / 2**20,
                "temp_c": None,
            }
        )
    return out
