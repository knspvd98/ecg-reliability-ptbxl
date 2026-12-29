"""Resume the frozen VCG pilot with bounded coalescing of adjacent byte ranges."""

import argparse
import time
from pathlib import Path

import echonext_vector_queue as campaign
from echonext_wall_thickness import AuthorizedRanges
from requests import RequestException
from threadpoolctl import threadpool_limits
from urllib3.exceptions import HTTPError

ORIGINAL_ROWS = 8
MAX_JOINED_ROWS = 24


class CoalescedRanges(campaign.BoundedRanges):
    def waveforms(self, name, n, windows):
        merged, pieces = [], []
        for a, b in windows:
            if merged and merged[-1][1] == a and b - merged[-1][0] <= MAX_JOINED_ROWS:
                merged[-1] = (merged[-1][0], b)
                pieces[-1].append(b - a)
            else:
                merged.append((a, b))
                pieces.append([b - a])
        longest = max(length for lengths in pieces for length in lengths)
        self.uses_coalescing = True
        try:
            for lengths, wave in zip(pieces, super().waveforms(name, n, merged), strict=True):
                start = 0
                for length in lengths:
                    yield wave[start : start + length]
                    start += length
        finally:
            self.uses_coalescing = False
        if longest > ORIGINAL_ROWS:
            raise ValueError("Unexpected logical window geometry")

    def read(self, name, start=None, end=None):
        # The 2500 by 12 geometry is checked by the inherited NumPy reader.
        # For float64, eight rows already occupy 1.92 MB.
        if start is None or end - start + 1 <= 1_920_000 or not getattr(self, "uses_coalescing", False):
            return super().read(name, start, end)
        if time.time() >= self.deadline:
            raise TimeoutError("Campaign waveform cutoff")
        try:
            return AuthorizedRanges.read(self, name, start, end)
        except (RequestException, HTTPError, OSError, ValueError) as error:
            if isinstance(error, ValueError) and not str(error).endswith(("429", "500", "502", "503", "504")):
                raise
            byte_count, total = end - start + 1, None
            # Both possible dtypes have a common 960,000-byte aligned block size.
            size = 960_000
            chunks = []
            for at in range(start, end + 1, size):
                raw, length = super().read(name, at, min(at + size - 1, end))
                if total is not None and length != total:
                    raise ValueError("EchoNext remote size changed between fallback subranges") from error
                total = length
                chunks.append(raw)
            joined = b"".join(chunks)
            if len(joined) != byte_count:
                raise ValueError("Incomplete coalesced range") from error
            return joined, total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "metadata", "reference", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    campaign.BoundedRanges = CoalescedRanges
    with threadpool_limits(limits=1):
        campaign.run(parser.parse_args())
