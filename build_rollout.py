"""Build the rollout library with a 64-bit C++17 compiler."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LIBRARY = ROOT / "build" / ("rollout.dll" if os.name == "nt" else
                            "rollout.dylib" if sys.platform == "darwin" else "rollout.so")


def build():
    LIBRARY.parent.mkdir(exist_ok=True)
    flags = ["-static"] if os.name == "nt" else ["-fPIC"]
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-shared", *flags,
                    str(ROOT / "rollout.cpp"), "-o", str(LIBRARY)], check=True)


if __name__ == "__main__":
    build()
