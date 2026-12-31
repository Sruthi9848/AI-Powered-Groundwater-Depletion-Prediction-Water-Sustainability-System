"""Command line: load a groundwater file and print its quality report."""
import argparse
import sys

from src.data.ingestion import DataLoadError, load_groundwater
from src.data.validation import validate_groundwater


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="CSV or Excel file")
    parser.add_argument("--map", action="append", default=[], metavar="canonical=Header")
    parser.add_argument("--negate-levels", action="store_true")
    args = parser.parse_args()
    try:
        column_map = dict(item.split("=", 1) for item in args.map)
        df = load_groundwater(args.path, column_map=column_map, negate_levels=args.negate_levels)
    except (DataLoadError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    report = validate_groundwater(df)
    print(report.model_dump_json(indent=2))
    return 0 if report.is_valid else 1


if __name__ == "__main__":
    sys.exit(main())
