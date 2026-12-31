"""Build the Rust backend of `run_microwave_scan` and put it into the package.

Needs a Rust compiler (https://rustup.rs). Run from anywhere with the project's Python:

    .venv/Scripts/python.exe scripts/build_native.py

The result runs on any CPU of this type and uses AVX2 or AVX-512 if the CPU has it. Extra
arguments go to cargo, for example `--offline`.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "native"


def main() -> None:
    env = os.environ | {"PYO3_PYTHON": sys.executable}
    subprocess.run(
        ["cargo", "build", "--release", "--locked", *sys.argv[1:]], cwd=CRATE, env=env, check=True
    )
    release = Path(env.get("CARGO_TARGET_DIR", CRATE / "target")) / "release"
    if sys.platform == "win32":
        built, name = release / "_native.dll", "_native.pyd"
    else:
        suffix = "dylib" if sys.platform == "darwin" else "so"
        built, name = release / f"lib_native.{suffix}", "_native.abi3.so"
    target = ROOT / "src" / "state_prep" / name
    try:
        shutil.copy2(built, target)
    except PermissionError:
        sys.exit(f"{target} is in use. Close every Python process that uses it and try again.")
    print(f"Built {target}")


if __name__ == "__main__":
    main()
