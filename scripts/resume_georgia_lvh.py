"""Resume the locked Georgia comparison with bounded retries for transport failures."""

import argparse
import time
from pathlib import Path

import georgia_lvh_replay as replay
import requests
import torch

RETRYABLE = {429, 500, 502, 503, 504}
original_fetch = replay.fetch


def retry_fetch(session, path, limit, deadline):
    for attempt in range(5):
        try:
            return original_fetch(session, path, limit, deadline)
        except requests.RequestException as error:
            response = error.response
            if response is not None and response.status_code not in RETRYABLE:
                raise
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, max(0, deadline - time.time())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "decision", "cache", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deadline", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    # The locked experiment hashes the original module. Change transport only.
    replay.fetch = retry_fetch
    try:
        replay.run(args)
    finally:
        replay.fetch = original_fetch


if __name__ == "__main__":
    main()
