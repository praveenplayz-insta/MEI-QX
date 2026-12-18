from contextlib import contextmanager
from pathlib import Path
import os, time

@contextmanager
def scheduler_lock(path, timeout=0.0):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    f = open(p, "a+"); acquired = False; start = time.monotonic()
    try:
        while not acquired:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    if f.read(1) == "": f.seek(0); f.write("0"); f.flush()
                    f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except (BlockingIOError, OSError):
                if timeout <= 0 or time.monotonic()-start >= timeout:
                    raise TimeoutError("Another MEI-QX scheduler is already running")
                time.sleep(0.1)
        yield
    finally:
        if acquired:
            if os.name == "nt":
                import msvcrt
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()
