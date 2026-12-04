"""Host CPU/RAM and the server's own CPU/RAM (Docker cgroup v2, or the native process tree)."""
import os
import re
import sys

import psutil

NCPU = os.cpu_count()
LINUX = sys.platform.startswith("linux")


def host_cpu_ticks():
    """(total, idle) CPU time counters."""
    if LINUX:
        v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        return sum(v), v[3] + v[4]  # idle + iowait
    t = psutil.cpu_times()
    return sum(t), t.idle


def host_ram_used():
    if LINUX:
        m = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo")}
        return m["MemTotal"] - m["MemAvailable"]
    v = psutil.virtual_memory()
    return v.total - v.available


class CgroupStats:
    """A Docker container's cgroup (v2). anon = the server's own RAM; current also counts page cache."""
    def __init__(self, container_id):
        self.path = f"/sys/fs/cgroup/system.slice/docker-{container_id}.scope"

    def _read(self, name):
        try:
            return open(f"{self.path}/{name}").read()
        except OSError:
            return None

    def cpu_usec(self):
        t = self._read("cpu.stat")
        return int(re.search(r"usage_usec (\d+)", t).group(1)) if t else None

    def mem(self):
        cur, st = self._read("memory.current"), self._read("memory.stat")
        anon = int(re.search(r"^anon (\d+)", st, re.M).group(1)) if st else None
        return (int(cur) if cur else None), anon


class ProcessStats:
    """A natively started server and its children."""
    def __init__(self, pid):
        self.p = psutil.Process(pid)

    def _all(self):
        try:
            return [self.p] + self.p.children(recursive=True)
        except psutil.Error:
            return []

    def cpu_usec(self):
        t = 0.0
        for q in self._all():
            try:
                c = q.cpu_times()
                t += c.user + c.system
            except psutil.Error:
                pass
        return int(t * 1e6)

    def mem(self):
        rss = 0
        for q in self._all():
            try:
                rss += q.memory_info().rss
            except psutil.Error:
                pass
        return rss, rss


class NoStats:
    def cpu_usec(self):
        return None

    def mem(self):
        return None, None
