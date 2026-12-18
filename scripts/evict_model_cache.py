#!/usr/bin/env python3
"""Drop clean Linux page cache for model safetensors via POSIX_FADV_DONTNEED.

On NVIDIA Grace-Blackwell GB300 (NUMA Node 0 = Grace LPDDR5X, Node 1 = GPU HBM3e),
Linux's default zone_reclaim_mode=0 spills pinned CPU allocations onto Node 1 (HBM3e)
before evicting clean checkpoint page cache on Node 0. Running this before container
launch ensures the full ~496 GiB Grace LPDDR5X pool is free for Engram THP, the
pinned cold-expert arena, and the UVA MLA KV pool with zero Node-1 HBM spillover.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def evict_dir(model_dir: Path) -> tuple[int, float]:
    count = 0
    total_bytes = 0
    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")
    for entry in sorted(model_dir.iterdir()):
        if not entry.is_file():
            continue
        try:
            fd = os.open(str(entry), os.O_RDONLY)
            try:
                st = os.fstat(fd)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                total_bytes += st.st_size
                count += 1
            finally:
                os.close(fd)
        except OSError as exc:
            print(f"Warning: could not evict {entry.name}: {exc}", file=sys.stderr)
    return count, total_bytes / (1 << 30)


def main() -> None:
    target = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else os.environ.get("MODEL_DIR", os.path.expanduser("~/models/DeepSeek-V4.1-Flash-1214"))
    )
    count, gib = evict_dir(target)
    print(f"Evicted clean page cache for {count} files ({gib:.2f} GiB) under {target}.")


if __name__ == "__main__":
    main()
