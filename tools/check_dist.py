# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check that a built wheel carries every file the plugin loads at run time.

The pull requests' copies under upstream/<feature>/vllm/... have no __init__.py
and ship only as namespace packages: a packaging change could drop them, and no
import here would notice.

    python tools/check_dist.py dist/*.whl
"""

import sys
import zipfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def main() -> None:
    (wheel,) = sys.argv[1:]
    names = set(zipfile.ZipFile(wheel).namelist())
    expected = {
        str(p.relative_to(SRC))
        for p in (SRC / "vllm_knapsack_weight_replication").rglob("*.py")
        if "__pycache__" not in p.parts
    }
    missing = sorted(expected - names)
    if missing:
        sys.exit(f"{wheel} lacks {len(missing)} files: {missing[:10]}")
    manifests = [n for n in names if n.endswith("/manifest.py") and "/upstream/" in n]
    if not manifests:
        sys.exit(f"{wheel} has no upstream/<feature>/manifest.py")
    # Development tools (sync_pr.py, the offline planner) and tests stay out.
    stray = sorted(n for n in names if n.split("/")[0] in ("tools", "tests"))
    if stray:
        sys.exit(f"{wheel} ships development files: {stray[:10]}")
    if not any(n.endswith("entry_points.txt") for n in names):
        sys.exit(f"{wheel} has no entry_points.txt (vllm.general_plugins)")
    print(f"{wheel}: {len(expected)} source files, {len(manifests)} manifests")


if __name__ == "__main__":
    main()
