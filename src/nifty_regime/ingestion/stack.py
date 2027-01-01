"""Join the old-format and new-format files into one NIFTY table per year.

Run it:
    uv run python -m nifty_regime.ingestion.stack

Output: data/parquet/fo_nifty/year=2024/data.parquet (one folder per year).
Running it again simply overwrites the files. The raw zips are never changed.
"""

import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl

from nifty_regime.config import load_settings
from nifty_regime.ingestion.normalize import NEW_COLUMNS, normalize_old


def read_new(path: Path) -> pl.DataFrame:
    """One new-format file in, its NIFTY rows out. Nothing is converted or calculated.

    NSE's own NewBrdLotQty is kept exactly as published.
    """
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    table = pl.read_csv(raw, infer_schema=False).filter(pl.col("TckrSymb") == "NIFTY")

    columns = []
    for name, kind in NEW_COLUMNS.items():
        value = pl.when(pl.col(name) != "").then(pl.col(name))  # empty text becomes null
        # text needs its own method to become a date; other types can simply be cast
        value = value.str.to_date() if kind == pl.Date else value.cast(kind)
        columns.append(value.alias(name))
    return table.select(columns)


def read_any(path: Path) -> pl.DataFrame:
    """Pick the reader from the file name: BhavCopy_... is new, fo...bhav is old."""
    return read_new(path) if path.name.startswith("BhavCopy") else normalize_old(path)


def file_date(path: Path) -> date:
    """The trade date written in the file name."""
    if path.name.startswith("BhavCopy"):  # BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip
        return datetime.strptime(path.name.split("_")[6], "%Y%m%d").date()
    return datetime.strptime(path.name[2:11], "%d%b%Y").date()  # fo05JUL2024bhav.csv.zip


def read_checked(path: Path) -> pl.DataFrame:
    """Read one file and make sure the date inside it is the date in its name.

    This catches a file that was saved under the wrong day (for example on a holiday).
    """
    table = read_any(path)
    inside = table["TradDt"].unique().to_list()
    if inside != [file_date(path)]:
        raise ValueError(f"{path.name}: dates inside the file are {inside}")
    return table


def build() -> None:
    """Read every raw F&O file, one year at a time, and save that year as Parquet."""
    root = load_settings().paths.data_root
    year_folders = sorted((root / "raw" / "fo_bhavcopy").iterdir())

    for folder in year_folders:
        files = sorted(folder.glob("*.zip"))
        if not files:
            continue
        year = pl.concat([read_checked(path) for path in files])

        year = year.sort("TradDt", "FinInstrmTp", "XpryDt", "StrkPric", "OptnTp")
        target = root / "parquet" / "fo_nifty" / f"year={folder.name}" / "data.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        year.write_parquet(target, compression="zstd")
        print(f"{folder.name}: {len(files)} days, {year.height:,} rows")


if __name__ == "__main__":
    build()
