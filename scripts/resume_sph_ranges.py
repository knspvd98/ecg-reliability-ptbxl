"""Resume the frozen uncompressed SPH tar evaluation with bounded HTTP ranges."""

import argparse
import time
from pathlib import Path

import ecg_sph_transfer as experiment
import torch
from requests import RequestException
from urllib3.exceptions import HTTPError

CHUNK = 8 * 1024 * 1024
original = experiment.request


class BoundedTar:
    def __init__(self, session, url, start, deadline):
        self.session = session
        self.url = url
        self.position = start
        self.response = None
        self.end = start - 1
        self.deadline = deadline
        self.raw = self
        self.status_code = 206
        self.headers = dict(
            ETag=experiment.ARCHIVE_ETAG,
            **{"Content-Range": f"bytes {start}-{experiment.ARCHIVE_N - 1}/{experiment.ARCHIVE_N}"},
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.response is not None:
            self.response.close()

    def raise_for_status(self):
        self.open_range()

    def open_range(self):
        if time.time() >= self.deadline:
            raise TimeoutError("Current usage window ended")
        if self.response is not None:
            self.response.close()
        first = self.position
        self.end = min(first + CHUNK, experiment.ARCHIVE_N) - 1
        self.response = original(self.session, self.url, first, self.end)
        self.response.raise_for_status()
        if (
            self.response.status_code != 206
            or self.response.headers.get("Content-Range") != f"bytes {first}-{self.end}/{experiment.ARCHIVE_N}"
            or self.response.headers.get("ETag") != experiment.ARCHIVE_ETAG
        ):
            raise ValueError("SPH archive changed or range response was not exact")

    def read(self, n):
        data = bytearray()
        while n and self.position < experiment.ARCHIVE_N:
            for attempt in range(4):
                try:
                    if self.position > self.end:
                        self.open_range()
                    ask = min(n, self.end - self.position + 1)
                    value = self.response.raw.read(ask)
                    if len(value) != ask:
                        raise OSError("SPH returned a partial range body")
                    break
                except (HTTPError, RequestException, OSError) as error:
                    if isinstance(error, TimeoutError) or attempt == 3:
                        raise OSError("SPH stream read retries exhausted") from error
                    self.end = self.position - 1
                    time.sleep(1 + attempt)
            data.extend(value)
            self.position += ask
            n -= ask
        return bytes(data)


def run(args):
    def request(session, url, start, end=None):
        if url == experiment.ARCHIVE and start is not None and end is None:
            return BoundedTar(session, url, start, args.deadline)
        return original(session, url, start, end)

    experiment.request = request
    torch.set_num_threads(1)
    experiment.run(args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("work", "cache", "output"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--deadline", required=True, type=int)
    run(cli.parse_args())
