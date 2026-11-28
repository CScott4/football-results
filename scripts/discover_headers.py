"""Download every Premier League season file and report the column headers."""
import csv
import io
import urllib.request
from collections import Counter
from pathlib import Path

RAW_DIR = Path("data/raw")
URL = "https://football-data.co.uk/mmz4281/{code}/E0.csv"


def season_codes(first_year=1993, last_year=2026):
    """1993 -> '9394', 2026 -> '2627'."""
    for y in range(first_year, last_year + 1):
        yield f"{y % 100:02d}{(y + 1) % 100:02d}"


def download(code):
    path = RAW_DIR / f"E0_{code}.csv"
    if path.exists():
        return path
    print(f"Downloading {code} ...")
    with urllib.request.urlopen(URL.format(code=code), timeout=30) as resp:
        path.write_bytes(resp.read())
    return path


def read_header(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")  # some older files are not UTF-8
    return next(csv.reader(io.StringIO(text)))


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    headers = {}
    for code in season_codes():
        try:
            path = download(code)
            headers[code] = read_header(path)
        except Exception as exc:  # report and keep going
            print(f"FAILED {code}: {exc}")

    lines = []
    for code, cols in headers.items():
        lines.append(f"{code}: {', '.join(cols)}")

    counts = Counter(col for cols in headers.values() for col in set(cols))
    lines.append("")
    lines.append(f"Columns present in {len(headers)} seasons, with counts:")
    for col, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {col}: {n}")

    report = "\n".join(lines)
    (RAW_DIR / "headers_report.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()