"""Count locally allocated storage before writing an experiment cache."""

import os
from pathlib import Path

CAP_BYTES = 5_000_000_000


def require_space(work, pending_bytes):
    private = Path.home() / ".local/share/mimic-mini-echo-1.0.1"
    roots = [
        work / name
        for name in (
            "nih-expert-expansion",
            "nih-direct-pneumothorax",
            "bounded-campaign",
            "sustained-campaign",
            "plan-12w",
        )
    ]
    roots.extend([private, work.parent / "outputs"])
    allocated = 0
    seen = set()
    for root in roots:
        for directory, _, names in os.walk(root):
            for name in names:
                entry = os.lstat(Path(directory) / name)
                file_id = (entry.st_dev, entry.st_ino)
                if file_id not in seen:
                    seen.add(file_id)
                    allocated += entry.st_blocks * 512
    if allocated + pending_bytes > CAP_BYTES:
        raise RuntimeError(f"Campaign storage allowance: {allocated:,} bytes allocated, {pending_bytes:,} reserved")
    return allocated
