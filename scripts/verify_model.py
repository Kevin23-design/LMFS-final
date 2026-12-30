"""Check the four released weight files before using them."""

import argparse
import hashlib
from pathlib import Path


def verify(root):
    for line in Path(__file__).with_name("weights.sha256").read_text().splitlines():
        expected, name = line.split()
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")
        print(name, "OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    verify(parser.parse_args().model_dir)
