"""Read a manually verified KRX regular review (.xlsx); print a JSON snapshot only.

The workbook does not specify the exact effective date. Check the notice and
choose a conservative exclusive expiry before the next review. No network I/O.
"""

import argparse
from datetime import date
import json
from pathlib import Path
import re
from zipfile import BadZipFile


def stocks(rows, offset=0):
    result = {}
    tickers = set()
    for row in rows:
        isin, name = row[offset:offset + 2]
        if isin is None and name is None:
            continue
        if (not isinstance(isin, str) or not re.fullmatch(r"KR7[0-9][0-9A-Z]{5}[0-9]{3}", isin)
                or not isinstance(name, str) or not name.strip() or name.startswith("=")):
            raise ValueError(f"Invalid KRX stock row: {isin!r}, {name!r}")
        # ISO 6166 check digit, including alphanumeric Korean ticker codes.
        digits = "".join(str(int(c, 36)) for c in isin)
        if sum(sum(divmod(int(c) * (1 + i % 2), 10))
               for i, c in enumerate(reversed(digits))) % 10:
            raise ValueError(f"Invalid ISIN checksum: {isin}")
        if isin[3:9] in tickers:
            raise ValueError(f"Duplicate KRX ticker: {isin[3:9]}")
        tickers.add(isin[3:9])
        result[isin] = name.strip()
    return result


def snapshot(book, source, effective, expires):
    if not re.fullmatch(r"https://index\.krx\.co\.kr/board/MKD01040000/bbs#view=[1-9][0-9]*", source):
        raise ValueError("Expected a KRX index notice URL ending in #view=<number>")
    start, stop = date.fromisoformat(effective), date.fromisoformat(expires)
    if start.isoformat() != effective or stop.isoformat() != expires or start >= stop:
        raise ValueError("Use YYYY-MM-DD and an exclusive expiry after the effective date")

    members = list(book["KOSDAQ 150 구성종목"].values)
    changes = list(book["KOSDAQ 150 편출입"].values)
    headers = ("종목코드", "종목명")
    if (len(members) < 4 or len(changes) < 5
            or members[0][0] != "KOSDAQ 150 지수 구성종목" or members[2][:2] != headers
            or changes[0][0] != "KOSDAQ 150 지수 편입/편출 종목"
            or changes[2][:4] != ("편입", None, "편출", None) or changes[3][:4] != headers * 2):
        raise ValueError("Unexpected KOSDAQ 150 workbook headers")

    current = stocks(members[3:])
    added, removed = stocks(changes[4:]), stocks(changes[4:], 2)
    if len(current) != 150:
        raise ValueError(f"Expected 150 unique KOSDAQ members, got {len(current)}")
    if (not added or not removed or not added.items() <= current.items()
            or {s[3:9] for s in removed} & {s[3:9] for s in current}):
        raise ValueError("Inconsistent KOSDAQ 150 additions or removals")
    return {"source": source, "effective": effective, "expires": expires,
            "members": sorted(current), "removed": sorted(removed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--source", required=True, help="KRX index notice URL")
    parser.add_argument("--effective", required=True, help="YYYY-MM-DD, inclusive")
    parser.add_argument("--expires", required=True, help="YYYY-MM-DD, exclusive")
    args = parser.parse_args()
    try:
        from openpyxl import load_workbook
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError:
        parser.error("This optional importer requires openpyxl")
    try:
        book = load_workbook(args.workbook, read_only=True, data_only=False, keep_links=False)
        try:
            data = snapshot(book, args.source, args.effective, args.expires)
        finally:
            book.close()
    except (OSError, BadZipFile, InvalidFileException, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
