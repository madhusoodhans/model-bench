"""GPU metrics, one module per vendor. Each backend exposes the same small interface:

  mem_used()      bytes of GPU memory in use (whole system memory for unified-memory machines)
  power_w()       board / GPU power in watts, or None
  busy_pct()      GPU busy %, or None
  mem_busy_pct()  memory-controller activity %, or None
  describe()      text recorded in env.json (product name, driver ...)
"""
import importlib


def backend(hw):
    return importlib.import_module(f".{hw['vendor']}", __name__).Metrics(hw)
