"""Apple silicon. Memory is unified, so "GPU memory" is system memory in use.

GPU busy % and power need `powermetrics`, which only runs as root; they are recorded when
passwordless `sudo -n powermetrics` works, and left empty otherwise.
"""
import platform
import re
import subprocess
import threading

import psutil


class Metrics:
    def __init__(self, hw):
        self._power = self._busy = None
        self._proc = None
        try:
            self._proc = subprocess.Popen(["sudo", "-n", "powermetrics", "--samplers", "gpu_power", "-i", "200"],
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            threading.Thread(target=self._read, daemon=True).start()
        except Exception:
            self._proc = None

    def _read(self):
        for line in self._proc.stdout:
            m = re.search(r"GPU (?:HW )?active residency:\s*([\d.]+)%", line)
            if m:
                self._busy = float(m.group(1))
            m = re.search(r"GPU Power:\s*(\d+)\s*mW", line)
            if m:
                self._power = int(m.group(1)) / 1000

    def mem_used(self):
        v = psutil.virtual_memory()
        return v.total - v.available

    def power_w(self):
        return self._power

    def busy_pct(self):
        return self._busy

    def mem_busy_pct(self):
        return None

    def describe(self):
        r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], capture_output=True, text=True)
        return f"{platform.platform()}\n{r.stdout}"
