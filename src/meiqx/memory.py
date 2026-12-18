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


def _unescape_mount_path(value):
    """Decode the escaped whitespace/backslash forms used by mountinfo."""
    return (
        value.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _discover_cgroup_paths(cgroup_file, mountinfo_file):
    """Find the current process's cgroup directory and its limiting ancestors."""
    try:
        cgroup_lines = cgroup_file.read_text().splitlines()
        mount_lines = mountinfo_file.read_text().splitlines()
    except OSError:
        return []

    memberships = []
    for line in cgroup_lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, group_path = parts
        if hierarchy == "0" and not controllers:
            memberships.append(("v2", group_path))
        elif "memory" in controllers.split(","):
            memberships.append(("v1", group_path))

    discovered = []
    for version, group_path in memberships:
        for line in mount_lines:
            if " - " not in line:
                continue
            left, right = line.split(" - ", 1)
            mount_fields = left.split()
            fs_fields = right.split()
            if len(mount_fields) < 5 or len(fs_fields) < 3:
                continue

            fs_type = fs_fields[0]
            if version == "v2" and fs_type != "cgroup2":
                continue
            if version == "v1" and (
                fs_type != "cgroup" or "memory" not in ",".join(fs_fields[1:])
            ):
                continue

            mount_root = Path(_unescape_mount_path(mount_fields[3]))
            mount_point = Path(_unescape_mount_path(mount_fields[4]))
            process_group = Path(group_path)
            try:
                relative = process_group.relative_to(mount_root)
            except ValueError:
                # Cgroup namespaces can expose the process's group as "/"
                # even when the host mount root is a deeper directory.
                if process_group == Path("/"):
                    relative = Path(".")
                else:
                    continue

            current = mount_point / relative
            while True:
                discovered.append((version, current))
                if current == mount_point or mount_point not in current.parents:
                    break
                current = current.parent
            break

    return discovered


def _remaining_from_cgroup_dir(version, directory):
    if version == "v2":
        limit_name, usage_name = "memory.max", "memory.current"
    else:
        limit_name = "memory.limit_in_bytes"
        usage_name = "memory.usage_in_bytes"

    try:
        limit_text = (directory / limit_name).read_text().strip()
        usage = int((directory / usage_name).read_text().strip())
        if limit_text == "max":
            return None
        limit = int(limit_text)
        if 0 < limit < _UNLIMITED_CGROUP_LIMIT and usage >= 0:
            return max(0, limit - usage) // _MIB
    except (OSError, ValueError):
        pass
    return None


def _cgroup_remaining_mb(
    root=Path("/sys/fs/cgroup"),
    cgroup_file=Path("/proc/self/cgroup"),
    mountinfo_file=Path("/proc/self/mountinfo"),
):
    """Return the tightest remaining cgroup memory limit, or None if absent."""
    candidates = _discover_cgroup_paths(cgroup_file, mountinfo_file)
    candidates.extend([("v2", root), ("v1", root / "memory")])

    remaining_values = []
    seen = set()
    for version, directory in candidates:
        key = (version, str(directory))
        if key in seen:
            continue
        seen.add(key)
        remaining = _remaining_from_cgroup_dir(version, directory)
        if remaining is not None:
            remaining_values.append(remaining)

    return min(remaining_values) if remaining_values else None


def available_memory_mb():
    """Return usable free RAM, respecting host and hierarchical cgroup limits.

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
        raise MemoryError(f"Only {available} MB available; need {min_free_mb} MB")
    return available
