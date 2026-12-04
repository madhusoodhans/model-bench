"""NVIDIA via NVML (pip install nvidia-ml-py); falls back to nvidia-smi, which is slower per sample."""
import subprocess


class Metrics:
    def __init__(self, hw):
        self.idx = hw.get("gpu_indices", [0])
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.idx]
        except Exception:
            self.nv = None

    def _smi(self):
        q = "memory.used,power.draw,utilization.gpu,utilization.memory"
        r = subprocess.run(["nvidia-smi", f"--id={','.join(map(str, self.idx))}", f"--query-gpu={q}",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True)
        rows = [[float(x) if x.strip() not in ("[N/A]", "N/A") else None for x in l.split(",")]
                for l in r.stdout.strip().splitlines()]
        return rows

    def _agg(self, i, nvml_fn, scale=1.0, mean=False):
        if self.nv:
            try:
                v = [nvml_fn(h) for h in self.h]
            except Exception:
                return None
        else:
            v = [r[i] for r in self._smi() if r[i] is not None]
        if not v:
            return None
        s = sum(v) * scale
        return s / len(v) if mean else s

    def mem_used(self):
        if self.nv:
            return int(self._agg(0, lambda h: self.nv.nvmlDeviceGetMemoryInfo(h).used) or 0)
        return int((self._agg(0, None) or 0) * 1024 ** 2)

    def power_w(self):
        if self.nv:
            return self._agg(1, lambda h: self.nv.nvmlDeviceGetPowerUsage(h), 1e-3)
        return self._agg(1, None)

    def busy_pct(self):
        if self.nv:
            return self._agg(2, lambda h: self.nv.nvmlDeviceGetUtilizationRates(h).gpu, mean=True)
        return self._agg(2, None, mean=True)

    def mem_busy_pct(self):
        if self.nv:
            return self._agg(3, lambda h: self.nv.nvmlDeviceGetUtilizationRates(h).memory, mean=True)
        return self._agg(3, None, mean=True)

    def describe(self):
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"],
                           capture_output=True, text=True)
        return r.stdout
