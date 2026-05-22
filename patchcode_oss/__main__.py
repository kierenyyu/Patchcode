from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="patchcode",
        description="PATCHCODE open-source reference implementation",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the installed package version and exit.",
    )
    args = parser.parse_args()

    if args.version:
        try:
            from importlib.metadata import PackageNotFoundError, version
        except ImportError:  # pragma: no cover
            from importlib_metadata import PackageNotFoundError, version  # type: ignore

        try:
            print(version("patchcode-oss"))
        except PackageNotFoundError:
            print("0.1.0")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
