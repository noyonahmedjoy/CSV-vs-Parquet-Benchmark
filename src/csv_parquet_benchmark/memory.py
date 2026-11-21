from __future__ import annotations

import sys

import psutil

BYTES_PER_MB = 1024**2


def current_rss_mb() -> float:
    return psutil.Process().memory_info().rss / BYTES_PER_MB


def peak_rss_mb() -> float:
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None)
    if peak is not None:
        return peak / BYTES_PER_MB
    import resource

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return max_rss / BYTES_PER_MB if sys.platform == "darwin" else max_rss / 1024
