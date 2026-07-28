import argparse
import shutil
import urllib.request
from pathlib import Path

from dispatchflow.constants import DEFAULT_MONTHS, TLC_BASE_URL


def download_month(month: str, destination: Path) -> Path:
    target = destination / f"yellow_tripdata_{month}.parquet"
    if target.exists() and target.stat().st_size > 1_000_000:
        return target
    destination.mkdir(parents=True, exist_ok=True)
    url = f"{TLC_BASE_URL}/yellow_tripdata_{month}.parquet"
    temporary = target.with_suffix(".parquet.part")
    request = urllib.request.Request(url, headers={"User-Agent": "DispatchFlow/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        with temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
    temporary.replace(target)
    return target


def download_dataset(
    destination: Path = Path("data/raw"), months: tuple[str, ...] = DEFAULT_MONTHS
) -> list[Path]:
    paths = []
    for month in months:
        path = download_month(month, destination)
        print(f"Ready: {path} ({path.stat().st_size / 1_000_000:.1f} MB)")
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official NYC TLC Parquet data.")
    parser.add_argument("--destination", type=Path, default=Path("data/raw"))
    parser.add_argument("--months", nargs="+", default=list(DEFAULT_MONTHS))
    args = parser.parse_args()
    download_dataset(args.destination, tuple(args.months))


if __name__ == "__main__":
    main()
