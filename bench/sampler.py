"""Samples GPU memory (peak), power, GPU busy %, memory activity and server/host CPU and RAM while a request runs."""
import threading
import time

from .host import NCPU, host_cpu_ticks, host_ram_used


class Sampler:
    def __init__(self, gpu, proc, interval=0.2):
        self.gpu, self.proc, self.interval = gpu, proc, interval
        self.peak, self._stop = 0, threading.Event()
        self.power, self.busy, self.membusy = [], [], []
        self.cg_peak = self.anon_peak = self.host_ram_peak = 0

    def __enter__(self):
        self.peak = self.gpu.mem_used()
        self._t0, self._cpu0, self._host0 = time.time(), self.proc.cpu_usec(), host_cpu_ticks()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.gpu.mem_used())
            for xs, fn in ((self.power, self.gpu.power_w), (self.busy, self.gpu.busy_pct), (self.membusy, self.gpu.mem_busy_pct)):
                v = fn()
                if v is not None:
                    xs.append(v)
            cg, anon = self.proc.mem()
            self.cg_peak, self.anon_peak = max(self.cg_peak, cg or 0), max(self.anon_peak, anon or 0)
            self.host_ram_peak = max(self.host_ram_peak, host_ram_used())
            time.sleep(self.interval)

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.gpu.mem_used())
        self._wall = time.time() - self._t0
        c1, (h1t, h1i) = self.proc.cpu_usec(), host_cpu_ticks()
        h0t, h0i = self._host0
        self.server_cores = ((c1 - self._cpu0) / 1e6 / self._wall
                             if c1 is not None and self._cpu0 is not None and self._wall else None)
        self.host_cpu_pct = 100 * (1 - (h1i - h0i) / (h1t - h0t)) if h1t > h0t else None

    def stats(self):
        avg = lambda xs: sum(xs) / len(xs) if xs else None
        pa = avg(self.power)
        return {"power_avg_w": pa, "power_max_w": max(self.power) if self.power else None,
                "energy_j": pa * self._wall if pa else None,
                "gpu_busy_avg_pct": avg(self.busy), "gpu_mem_busy_avg_pct": avg(self.membusy),
                "gpu_mem_busy_max_pct": max(self.membusy) if self.membusy else None,
                "server_cpu_cores": self.server_cores,
                "server_cpu_pct_of_host": 100 * self.server_cores / NCPU if self.server_cores is not None else None,
                "host_cpu_pct": self.host_cpu_pct,
                "server_ram_anon_peak_gb": self.anon_peak / 1e9, "server_cgroup_mem_peak_gb": self.cg_peak / 1e9,
                "host_ram_used_peak_gb": self.host_ram_peak / 1e9}
