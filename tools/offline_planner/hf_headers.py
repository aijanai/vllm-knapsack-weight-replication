"""Fetch safetensors headers (no weights) from HF repos with HTTP range requests."""

import concurrent.futures as cf
import json
import os
import struct
import sys
import urllib.request

# Usage: python3 hf_headers.py ORG/REPO [ORG/REPO ...]   (HF_TOKEN from the environment)
TOK = os.environ["HF_TOKEN"]
repos = sys.argv[1:]
H = {"Authorization": f"Bearer {TOK}"}


def get(url, rng=None):
    import time

    h = dict(H)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for attempt in range(6):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(url, headers=h), timeout=60
            ).read()
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))


out = json.load(open("headers.json")) if os.path.exists("headers.json") else {}
for repo in repos:
    info = json.loads(get(f"https://huggingface.co/api/models/{repo}"))
    files = [
        s["rfilename"]
        for s in info.get("siblings", [])
        if s["rfilename"].endswith(".safetensors")
    ]

    def hdr(f):
        u = f"https://huggingface.co/{repo}/resolve/main/{f}"
        n = struct.unpack("<Q", get(u, (0, 7)))[0]
        return json.loads(get(u, (8, 8 + n - 1)))

    t = {}
    with cf.ThreadPoolExecutor(6) as ex:
        for h in ex.map(hdr, files):
            for k, v in h.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    t[k] = [v["dtype"], v["shape"], b - a]
    out[repo.replace("/", "--")] = t
    print(
        repo,
        len(files),
        "files",
        len(t),
        "tensors",
        round(sum(v[2] for v in t.values()) / 1e9, 1),
        "GB",
        flush=True,
    )
    for f in ("config.json",):
        try:
            open(f"cfg_{repo.replace('/', '--')}.json", "wb").write(
                get(f"https://huggingface.co/{repo}/resolve/main/{f}")
            )
        except Exception as e:
            print("config", e)
json.dump(out, open("headers.json", "w"))
