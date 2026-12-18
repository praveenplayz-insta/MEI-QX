from pathlib import Path
import os

def available_memory_mb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"): return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError): pass
    if os.name == "nt":
        try:
            import ctypes
            class S(ctypes.Structure):
                _fields_ = [("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
            s=S(); s.dwLength=ctypes.sizeof(s)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)): return int(s.ullAvailPhys//(1024*1024))
        except Exception: pass
    return None

def require_memory(min_free_mb):
    n=available_memory_mb()
    if n is not None and n < min_free_mb: raise MemoryError(f"Only {n} MB available; need {min_free_mb} MB")
    return n
