"""No GPU metrics (timing only)."""


class Metrics:
    def __init__(self, hw):
        pass

    def mem_used(self):
        return 0

    def power_w(self):
        return None

    def busy_pct(self):
        return None

    def mem_busy_pct(self):
        return None

    def describe(self):
        return "no GPU metrics backend"
