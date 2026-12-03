"""Build the optional native collector from a verified external RocketSim checkout."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE_REVISION = "2da51b1dac7b8127127613a5ff30e490bdd70dd8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    source = args.source.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True)
    if revision != SOURCE_REVISION or dirty:
        parser.error(f"RocketSim source must be clean at {SOURCE_REVISION}")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = Path(__file__).resolve().parents[2]
    cmake = shutil.which("cmake")
    if cmake is None:
        parser.error("Install the native build group first: uv sync --locked --group native")
    build = root / "runs" / "native-build"
    subprocess.run(
        [
            cmake,
            "-S",
            str(root / "native"),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DROCKETSIM_SOURCE={source}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DOCTANE_OUTPUT={Path(__file__).parent}",
        ],
        check=True,
    )
    subprocess.run([cmake, "--build", str(build), "--parallel", str(args.jobs)], check=True)
    binary = next(Path(__file__).parent.glob("_native*.so"))
    sources = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "native").glob("*"))
        if p.is_file()
    }
    info = {
        "rocketsim_source": revision,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "sources": sources,
        "python": sys.version,
        "compiler": os.environ.get("CXX", "c++"),
    }
    binary.with_name("_native_build.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Built {binary}")


if __name__ == "__main__":
    main()
