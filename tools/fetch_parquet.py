"""Fetch a WikiText-103 raw parquet shard into data/parquet/ (gitignored).

    python3 tools/fetch_parquet.py 00      # train-00000-of-00002.parquet
    python3 tools/fetch_parquet.py 01      # train-00001-of-00002.parquet

The URL is the Hugging Face mirror of the corpus (Salesforce/wikitext,
wikitext-103-raw-v1).  The transfer is resumed with Range requests because the
connection can end early; the finished file is checked against the size and the
sha256 that Hugging Face records (the LFS oid).  loopread reads the parquet with
polars (pyarrow is not needed).
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "parquet")
BASE = ("https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
        "wikitext-103-raw-v1/train-000%s-of-00002.parquet")
SHARDS = {
    "00": ("train-00000-of-00002.parquet", 156987808,
           "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212"),
    "01": ("train-00001-of-00002.parquet", 157088770,
           "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(which, tries=60):
    os.makedirs(DATA, exist_ok=True)
    name, size, want = SHARDS[which]
    path = os.path.join(DATA, name)
    url = BASE % which
    t0 = time.time()
    for _ in range(tries):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= size:
            break
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0", "Range": "bytes=%d-%d" % (have, size - 1)})
        try:
            r = urllib.request.urlopen(req, timeout=120)
            with open(path, "ab") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:                      # partial read: resume from disk
            print("  retry:", type(e).__name__, str(e)[:80], flush=True)
    got = os.path.getsize(path) if os.path.exists(path) else 0
    if got != size:
        raise SystemExit("incomplete: %d of %d bytes" % (got, size))
    digest = sha256(path)
    if digest != want:
        raise SystemExit("sha256 mismatch: %s, expected %s" % (digest, want))
    print("%s ok: %d bytes, sha256 %s, %.1f s" % (name, got, digest[:16], time.time() - t0))


if __name__ == "__main__":
    fetch(sys.argv[1] if len(sys.argv) > 1 else "00")
