"""AMD Instinct / Radeon via the amdgpu sysfs files (no extra packages)."""
import glob
import subprocess


def _sum(files, scale=1.0):
    t, ok = 0.0, False
    for f in files:
        try:
            t += int(open(f).read()) * scale
            ok = True
        except (OSError, ValueError):
            pass
    return t if ok else None


class Metrics:
    def __init__(self, hw):
        dev = "/sys/class/drm/card*/device"
        self.vram = sorted(glob.glob(f"{dev}/mem_info_vram_used"))
        self.power = sorted(glob.glob(f"{dev}/hwmon/hwmon*/power1_input"))
        self.busy = sorted(glob.glob(f"{dev}/gpu_busy_percent"))
        self.membusy = sorted(glob.glob(f"{dev}/mem_busy_percent"))

    def mem_used(self):
        return int(_sum(self.vram) or 0)

    def power_w(self):
        return _sum(self.power, 1e-6)

    def busy_pct(self):
        return _sum(self.busy)

    def mem_busy_pct(self):
        return _sum(self.membusy)

    def describe(self):
        r = subprocess.run("rocm-smi --showproductname --showmeminfo vram --showuse 2>/dev/null | grep -E 'GFX|Total|use'",
                           shell=True, capture_output=True, text=True)
        return r.stdout
