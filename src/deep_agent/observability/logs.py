import json
import sys
import time
from contextlib import contextmanager


def emit(event: str, **fields) -> None:
    payload = {"ts": time.time(), "event": event, **fields}
    print(json.dumps(payload, default=str), file=sys.stdout, flush=True)


@contextmanager
def timed(event: str, **fields):
    start = time.time()
    emit(f"{event}.start", **fields)
    try:
        yield
        emit(f"{event}.end", duration_ms=int((time.time() - start) * 1000), **fields)
    except Exception as e:
        emit(f"{event}.error", duration_ms=int((time.time() - start) * 1000), error=str(e), **fields)
        raise
