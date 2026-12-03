"""Small read-only load diagnostics. No additional file reads or model operations."""
from contextlib import contextmanager
from datetime import datetime
import os
import sys

_seen = set()


def _emit(status, kind, source, detail=""):
    # stderr also keeps stdout-only machine interfaces (e.g. reserve_run) intact.
    print(f"[{status}] {datetime.now().astimezone().isoformat(timespec='seconds')} "
          f"pid={os.getpid()} kind={kind} source={str(source)!r}"
          f"{' ' + str(detail) if detail else ''}", file=sys.stderr, flush=True)


def load_ok(kind, source, *, once_key=None, detail=""):
    # A worker process has its own memory; pid avoids inherited fork state hiding its first read.
    key = (os.getpid(), kind, str(source) if once_key is None else once_key)
    if key not in _seen:
        _seen.add(key)
        _emit("LOAD_OK", kind, source, detail)


def load_failed(kind, source, exc):
    _emit("LOAD_FAILED", kind, source, f"{type(exc).__name__}: {str(exc)!r}")


@contextmanager
def load_notice(kind, source, *, once_key=None, detail=""):
    """Log only after the enclosed action returns; never swallow a load failure."""
    try:
        yield
    except Exception as exc:
        load_failed(kind, source, exc)
        raise
    else:
        load_ok(kind, source, once_key=once_key, detail=detail)


def read_logged(kind, source, reader, *args, once_key=None, detail="", **kwargs):
    with load_notice(kind, source, once_key=once_key, detail=detail):
        return reader(*args, **kwargs)
