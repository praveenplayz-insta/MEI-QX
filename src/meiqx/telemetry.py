"""Low-overhead runtime memory telemetry for worker process trees."""

from pathlib import Path

from .memory import available_memory_mb


class RuntimeSampler:
    """Sample an active worker and its descendants.

    Linux/Android use /procfs. The sum of process VmRSS values is an estimate:
    shared mappings can be counted more than once, and short spikes between
    samples can be missed. Other platforms still record available system RAM.
    """

    def __init__(self, interval_seconds=0.5, proc_root=Path("/proc")):
        self.interval_seconds = float(interval_seconds)
        self.proc_root = Path(proc_root)
        self.sample_count = 0
        self.peak_process_tree_rss_mb = None
        self.minimum_available_memory_mb = None
        self.procfs_available = (self.proc_root / "self" / "status").is_file()

    def sample(self, root_pid=None):
        self.sample_count += 1
        if root_pid is not None and self.procfs_available:
            rss_kb = process_tree_rss_kb(root_pid, self.proc_root)
            if rss_kb is not None:
                rss_mb = (rss_kb + 1023) // 1024
                if (
                    self.peak_process_tree_rss_mb is None
                    or rss_mb > self.peak_process_tree_rss_mb
                ):
                    self.peak_process_tree_rss_mb = rss_mb

        available = available_memory_mb()
        if available is not None and (
            self.minimum_available_memory_mb is None
            or available < self.minimum_available_memory_mb
        ):
            self.minimum_available_memory_mb = available

    def as_dict(self, duration_seconds):
        return {
            "duration_seconds": round(max(0.0, duration_seconds), 3),
            "process_tree_peak_rss_mb": self.peak_process_tree_rss_mb,
            "minimum_available_memory_mb": self.minimum_available_memory_mb,
            "memory_samples": self.sample_count,
            "memory_source": (
                "linux-procfs-vmrss" if self.procfs_available else "system-ram-only"
            ),
            "rss_note": (
                "Summed VmRSS for the worker and visible descendants; shared pages "
                "may be counted more than once and short peaks may be missed."
                if self.procfs_available
                else "Process-tree RSS is unavailable on this platform."
            ),
        }


def _read_process_rss_kb(pid, proc_root=Path("/proc")):
    """Read VmRSS in KiB for one process, returning None if it disappeared."""
    try:
        for line in (Path(proc_root) / str(pid) / "status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                return int(parts[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _read_children(pid, proc_root=Path("/proc")):
    """Read children created by any thread in this process."""
    task_root = Path(proc_root) / str(pid) / "task"
    try:
        thread_dirs = list(task_root.iterdir())
    except OSError:
        return []

    children = []
    for thread_dir in thread_dirs:
        try:
            raw = (thread_dir / "children").read_text().strip()
        except OSError:
            continue
        for item in raw.split():
            try:
                children.append(int(item))
            except ValueError:
                continue
    return children


def process_tree_rss_kb(root_pid, proc_root=Path("/proc")):
    """Return summed VmRSS for a process and visible descendants in KiB."""
    pending = [int(root_pid)]
    seen = set()
    total_kb = 0
    found = False
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        rss = _read_process_rss_kb(pid, proc_root)
        if rss is not None:
            total_kb += rss
            found = True
        pending.extend(
            child for child in _read_children(pid, proc_root) if child not in seen
        )
    return total_kb if found else None
