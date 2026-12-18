"""Available-memory detection with Linux cgroup limits."""

from pathlib import Path
import os

_MIB = 1024 * 1024
_UNLIMITED_CGROUP_LIMIT = 1 << 60


def _host_available_memory_mb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _cgroup_remaining_mb(root=Path("/sys/fs/cgroup")):
    """Return cgroup v2/v1 remaining memory, or None when not constrained."""
    # cgroup v2. "max" means no cgroup memory cap.
    try:
        limit_text = (root / "memory.max").read_text().strip()
        usage_text = (root / "memory.current").read_text().strip()
        if limit_text != "max":
            limit = int(limit_text)
            usage = int(usage_text)
            if 0 < limit < _UNLIMITED_CGROUP_LIMIT and usage >= 0:
                return max(0, limit - usage) // _MIB
    except (OSError, ValueError):
        pass

    # cgroup v1 commonly mounts its memory controller in /sys/fs/cgroup/memory.
    v1_root = root / "memory"
    try:
        limit = int((v1_root / "memory.limit_in_bytes").read_text().strip())
        usage = int((v1_root / "memory.usage_in_bytes").read_text().strip())
        if 0 < limit < _UNLIMITED_CGROUP_LIMIT and usage >= 0:
            return max(0, limit - usage) // _MIB
    except (OSError, ValueError):
        pass

    return None


def available_memory_mb():
    """Return usable free RAM, respecting both host and cgroup limits.

    On Linux, cgroup remaining memory is combined with MemAvailable using
    the lower value. On systems without cgroups, MemAvailable is used.
    """
    host_available = _host_available_memory_mb()
    cgroup_remaining = _cgroup_remaining_mb()

    candidates = [
        value for value in (host_available, cgroup_remaining)
        if value is not None
    ]
    if candidates:
        return min(candidates)

    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys // _MIB)
        except Exception:
            pass

    return None


def require_memory(min_free_mb):
    available = available_memory_mb()
    if available is not None and available < min_free_mb:
        raise MemoryError(
            f"Only {available} MB available; need {min_free_mb} MB"
        )
    return available
