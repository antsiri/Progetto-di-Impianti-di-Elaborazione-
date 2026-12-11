"""
Generate the static resources served during the test (random bytes).
"""

import os

from config import FILES, FILES_DIR


def main():
    FILES_DIR.mkdir(exist_ok=True)
    for name, size in FILES.items():
        (FILES_DIR / name).write_bytes(os.urandom(size))
        print(f"{name:16s} {size:>10,d} bytes")


if __name__ == "__main__":
    main()
