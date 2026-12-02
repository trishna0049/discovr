"""Process memory measurement without third-party dependencies.

Used to report peak memory of data pipelines. On Windows the value is the
process's peak working set (via ``GetProcessMemoryInfo``); on Linux/macOS it is
``ru_maxrss``. Returns ``None`` if the platform query fails.
"""

from __future__ import annotations

import sys


def peak_memory_mb() -> float | None:
    """Return this process's peak resident memory in MiB, or ``None`` if unavailable."""
    if sys.platform == "win32":
        return _peak_memory_windows()
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX, non-Windows platform
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and KiB on Linux.
    return peak / 2**20 if sys.platform == "darwin" else peak / 2**10


def _peak_memory_windows() -> float | None:
    """Query the peak working set size via the Win32 API."""
    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = (
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    get_info = kernel32.K32GetProcessMemoryInfo
    get_info.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    )
    get_info.restype = wintypes.BOOL

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not get_info(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters.PeakWorkingSetSize / 2**20
