"""Small timing helpers shared by the runner and adapters."""

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def elapsed(metrics: dict, key: str):
    started = time.perf_counter()
    try:
        yield
    finally:
        metrics[key] = metrics.get(key, 0.0) + time.perf_counter() - started


def save(path: Path, metrics: dict):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(metrics, stream, indent=2)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
