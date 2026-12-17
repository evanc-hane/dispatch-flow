"""Export aggregate reporting tables for Power BI."""
import argparse
import csv
from pathlib import Path

import duckdb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/marketplace.duckdb"))
    parser.add_argument("--output", type=Path, default=Path("powerbi/output"))
    args = parser.parse_args()
    if not args.database.is_file():
        raise FileNotFoundError(args.database)
    args.output.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(args.database), read_only=True)
    try:
        for name in ("Fact", "Entity", "DailyRank"):
            query = (Path(__file__).parent / f"{name}.sql").read_text(encoding="utf-8")
            rows = connection.execute(query)
            with (args.output / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([column[0] for column in rows.description])
                while batch := rows.fetchmany(10000):
                    writer.writerows(batch)
    finally:
        connection.close()


if __name__ == "__main__":
    main()
