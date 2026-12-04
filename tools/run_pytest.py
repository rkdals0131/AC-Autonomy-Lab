"""Run the Python tests (pytest) of the checkout pixi was started from, at below-normal CPU priority.

    pixi run test-fast                     # pytest -m "not slow"
    pixi run test-python                   # everything

Pixi tasks run in the manifest's folder, so `pixi run --manifest-path <main>/pixi.toml test-fast` started inside a
git worktree would test the main checkout. Pixi passes the folder it was started from as INIT_CWD; this script
tests the git checkout that contains it (a worktree, or the main checkout from any of its subfolders). Extra
arguments go to pytest.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def checkout_root() -> Path:
    start = os.environ.get("INIT_CWD") or os.getcwd()
    try:
        out = subprocess.run(["git", "-C", start, "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                             check=True).stdout.strip()
        root = Path(out)
    except (OSError, subprocess.CalledProcessError):
        root = HERE
    return root if (root / "tests" / "python").is_dir() else HERE


def main(argv: list[str]) -> int:
    root = checkout_root()
    sys.path.insert(0, str(root / "apps" / "laplab"))
    try:
        import lowprio
        lowprio.below_normal()          # the game may run on the same PC; children inherit the priority class
    except ImportError:
        pass
    import pytest
    os.chdir(root)
    # test paths given (a file, a folder or file::test): run only those; otherwise all of tests/python
    given = [a for a in argv if not a.startswith("-") and (root / a.split("::")[0]).exists()]
    target = [] if given else ["tests/python"]
    print(f"run_pytest: testing {root} {' '.join(given) or 'tests/python'}", flush=True)
    return int(pytest.main(["-p", "no:cacheprovider", *target, *argv]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
