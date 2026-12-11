"""Build the Linux native OT backend from the archived C++ source.

Run from a source checkout before using the default C-backed initializer:
    python scripts/build_ot.py

No compiler binaries are distributed. Historical benchmark compiler switches
were not recorded; this command intentionally avoids fast-math and host-specific
architecture switches. Compiler/runtime differences can affect last-bit values.
"""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    source = root / "src/scovot/transport/ot_func.cpp"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=os.environ.get("CXX", "g++"))
    parser.add_argument(
        "--output",
        type=Path,
        default=source.with_name("libot.so"),
        help="Output shared library; defaults to the source package's libot.so.",
    )
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("This build target is Linux libot.so; use a Linux environment.")
    compiler = shutil.which(args.compiler)
    if compiler is None:
        parser.error(f"C++ compiler not found: {args.compiler}. Install g++ or set CXX.")
    output = args.output.resolve()
    command = [
        compiler,
        "-O3",
        "-std=c++11",
        "-fPIC",
        "-shared",
        str(source),
        "-o",
        str(output),
    ]
    print(subprocess.check_output([compiler, "--version"], text=True).splitlines()[0])
    print(shlex.join(command), flush=True)
    subprocess.run(command, check=True)
    print(f"Built {output}", flush=True)


if __name__ == "__main__":
    main()
