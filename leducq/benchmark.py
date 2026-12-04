"""CPU FP32 fake-quant inference timing and transparent process memory sample."""
import argparse
import ctypes
import json
import platform
import time
from pathlib import Path
import numpy as np
from .network import load_model, Predictor
from .quantization import quantize, storage


def process_working_set():
    if platform.system() != "Windows":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return {"working_set_bytes": counters.WorkingSetSize, "peak_working_set_bytes": counters.PeakWorkingSetSize}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("artifacts/models/value_network_fp32_seed42.pth"))
    p.add_argument("--output", type=Path, default=Path("results/inference_benchmark.json"))
    args = p.parse_args(); model = load_model(args.model)
    rows = []
    for bits in ((32, 32, 32), (16, 16, 16), (8, 8, 8), (4, 4, 4)):
        candidate = quantize(model, bits); predictor = Predictor(candidate)
        for batch in (1, 15):
            x = np.random.default_rng(42).random((batch, 25)).astype(np.float32)
            for _ in range(20):
                predictor(x)
            times = []
            for _ in range(200):
                start = time.perf_counter_ns(); predictor(x); times.append(time.perf_counter_ns()-start)
            rows.append({"bits": bits, "batch": batch, "median_ns": float(np.median(times)),
                         "p95_ns": float(np.percentile(times, 95)), "storage": storage(model, bits),
                         "fake_parameter_bytes": sum(x.numel()*x.element_size() for x in candidate.parameters()),
                         "process_memory": process_working_set()})
    report = {"backend": "NumPy FP32 CPU (dequantized weights)", "python": platform.python_version(),
              "platform": platform.platform(), "numpy": np.__version__, "rows": rows,
              "interpretation": "Process memory includes Python, torch, reference/candidate/predictor and allocator caches. It is not isolated model memory. Timing does not benchmark low-bit kernels."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
