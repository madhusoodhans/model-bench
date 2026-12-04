"""Starts and stops the server under test: in Docker, as a native process, or not at all (external)."""
import os
import signal
import subprocess
import time
from pathlib import Path

import requests

from .host import CgroupStats, NoStats, ProcessStats


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"cmd failed ({r.returncode}): {cmd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


class Docker:
    def __init__(self, srv, log_dir):
        self.srv, self.log_dir, self.name = srv, Path(log_dir), srv["container"]
        self.base = f"http://127.0.0.1:{srv['host_port']}"

    def cmd(self):
        s = self.srv
        return (["docker", "run", "-d", "--name", self.name] + s["docker_args"]
                + ["-p", f"127.0.0.1:{s['host_port']}:{s['container_port']}", s["image"]] + s["args"])

    def start(self):
        sh(f"docker rm -f {self.name}", check=False)
        sh(self.cmd())
        cid = sh(f"docker inspect -f '{{{{.Id}}}}' {self.name}").strip()
        self.stats = CgroupStats(cid)

    def alive(self):
        return sh(f"docker inspect -f '{{{{.State.Running}}}}' {self.name}", check=False).strip() == "true"

    def logs(self):
        return sh(f"docker logs {self.name} 2>&1", check=False)

    def stop(self):
        sh(f"docker rm -f {self.name}", check=False)

    def describe(self):
        return {"image": self.srv["image"],
                "image_id": sh(f"docker image inspect -f '{{{{.Id}}}}' {self.srv['image']}", check=False).strip()}


class Native:
    def __init__(self, srv, log_dir):
        self.srv, self.log = srv, Path(log_dir) / "server.log"
        self.base = f"http://127.0.0.1:{srv['host_port']}"
        self.p = None

    def cmd(self):
        return self.srv["command"] + self.srv["args"]

    def start(self):
        env = dict(os.environ, **self.srv.get("env", {}))
        self.p = subprocess.Popen(self.cmd(), stdout=open(self.log, "w"), stderr=subprocess.STDOUT,
                                  env=env, start_new_session=True)
        self.stats = ProcessStats(self.p.pid)

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def logs(self):
        return self.log.read_text() if self.log.exists() else ""

    def stop(self):
        if self.alive():
            os.killpg(self.p.pid, signal.SIGTERM)
            try:
                self.p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(self.p.pid, signal.SIGKILL)

    def describe(self):
        return {"command": self.srv["command"],
                "version": sh(self.srv["command"] + ["--version"], check=False)[:500]}


class External:
    def __init__(self, srv, log_dir):
        self.srv, self.base, self.stats = srv, srv["base_url"].rstrip("/"), NoStats()

    def cmd(self):
        return ["(external server)", self.base]

    def start(self):
        pass

    def alive(self):
        return True

    def logs(self):
        return ""

    def stop(self):
        pass

    def describe(self):
        return {"base_url": self.base}


def launcher(srv, log_dir):
    return {"docker": Docker, "native": Native, "external": External}[srv["launch"]](srv, log_dir)


def auth_headers():
    k = os.environ.get("MB_API_KEY")
    return {"Authorization": "Bearer " + k} if k else {}


def wait_health(l, path, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not l.alive():
            full = l.logs()
            raise RuntimeError("server exited:\n" + "\n".join(full.splitlines()[-40:]))
        try:
            if requests.get(l.base + path, timeout=5, headers=auth_headers()).ok:
                return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError("server health timeout")


def stop_containers(names, log):
    stopped = []
    for c in names:
        if sh(f"docker inspect -f '{{{{.State.Running}}}}' {c}", check=False).strip() == "true":
            log("stopping container", c)
            sh(f"docker stop {c}")
            stopped.append(c)
    return stopped


def restart_containers(names, log, timeout=600):
    for c in names:  # one at a time: parallel GPU servers race for memory
        log("restarting container", c)
        sh(f"docker start {c}", check=False)
        ports = sh(f"docker port {c}", check=False).split()
        hp = next((x.split(":")[-1] for x in ports if x.startswith(("127.0.0.1:", "0.0.0.0:"))), None)
        ok, t0 = False, time.time()
        while hp and not ok and time.time() - t0 < timeout:
            for path in ("/health", "/v1/models", "/"):
                try:
                    ok = ok or requests.get(f"http://127.0.0.1:{hp}{path}", timeout=3).status_code < 500
                except Exception:
                    pass
            time.sleep(0 if ok else 5)
        log("  ", c, "healthy" if ok or not hp else "NOT healthy (check it)")
