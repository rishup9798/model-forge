"""How busy the GPU is, for the live training panel. Asks the driver's nvidia-smi (about 50 ms), at most
once per second however many pages ask; None when there is no NVIDIA GPU to ask."""

import subprocess
import threading
import time

_lock = threading.Lock()
_last = [0.0, None]
EVERY_S = 1.0     # our starting point: seconds one answer is reused


def _parse(line):
    name, load, used, total = (x.strip() for x in line.rsplit(",", 3))
    return {"name": name, "load": int(load), "used_gb": round(int(used) / 1024, 1), "total_gb": round(int(total) / 1024, 1)}


def read():
    with _lock:
        if time.monotonic() >= _last[0]:
            wait = EVERY_S
            try:
                out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
                _last[1] = _parse(out.strip())
            except (OSError, ValueError, subprocess.SubprocessError):
                _last[1], wait = None, 60.0
            _last[0] = time.monotonic() + wait
        return _last[1]


if __name__ == "__main__":
    assert _parse("NVIDIA GeForce RTX 5070 Laptop GPU, 87, 3174, 8151") == {
        "name": "NVIDIA GeForce RTX 5070 Laptop GPU", "load": 87, "used_gb": 3.1, "total_gb": 8.0}
    first, t = read(), time.perf_counter()
    assert read() is first and time.perf_counter() - t < 0.02          # reused, not asked again
    _last[0], real = 0.0, subprocess.run

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    subprocess.run = missing
    assert read() is None
    subprocess.run = real
    print("gpu load self-check passed", first)
