"""Turn one old-format NSE F&O file into the new (UDiFF) format, keeping only NIFTY rows.

Try it:
    uv run python -m nifty_regime.ingestion.normalize data/raw/fo_bhavcopy/2024/fo05JUL2024bhav.csv.zip
"""

import sys  # sys.argv = the words typed after the command
import zipfile  # opens .zip files
from pathlib import Path  # file paths

import polars as pl  # tables ("DataFrames")

# The 34 columns of the new format, in NSE's own order, with the type of each one.
# Old files do not have all of these. The missing ones stay empty (null).
NEW_COLUMNS = {
    "TradDt": pl.Date,  # trade date
    "BizDt": pl.Date,  # business date (not in old files)
    "Sgmt": pl.String,  # market segment
    "Src": pl.String,  # exchange
    "FinInstrmTp": pl.String,  # IDO = index option, IDF = index future
    "FinInstrmId": pl.Int64,  # NSE's internal id (not in old files)
    "ISIN": pl.String,  # (not in old files)
    "TckrSymb": pl.String,  # symbol, always NIFTY here
    "SctySrs": pl.String,  # (not in old files)
    "XpryDt": pl.Date,  # expiry date
    "FininstrmActlXpryDt": pl.Date,  # actual expiry date
    "StrkPric": pl.Float64,  # strike price (empty for futures)
    "OptnTp": pl.String,  # CE = call, PE = put (empty for futures)
    "FinInstrmNm": pl.String,  # contract name (not in old files)
    "OpnPric": pl.Float64,  # open
    "HghPric": pl.Float64,  # high
    "LwPric": pl.Float64,  # low
    "ClsPric": pl.Float64,  # close
    "LastPric": pl.Float64,  # last traded price (not in old files)
    "PrvsClsgPric": pl.Float64,  # previous close (not in old files)
    "UndrlygPric": pl.Float64,  # Nifty index level (not in old files)
    "SttlmPric": pl.Float64,  # settlement price
    "OpnIntrst": pl.Int64,  # open interest, in units
    "ChngInOpnIntrst": pl.Int64,  # change in open interest, in units
    "TtlTradgVol": pl.Int64,  # number of contracts traded
    "TtlTrfVal": pl.Float64,  # traded value in rupees
    "TtlNbOfTxsExctd": pl.Int64,  # number of trades (not in old files)
    "SsnId": pl.String,  # (not in old files)
    "NewBrdLotQty": pl.Int32,  # lot size = units in one contract (we calculate it)
    "Rmks": pl.String,
    "Rsvd1": pl.String,
    "Rsvd2": pl.String,
    "Rsvd3": pl.String,
    "Rsvd4": pl.String,
}


# every lot size NIFTY had while the old files were published (to July 2024).
# 65 started in October 2025, so it is left out: a noisy 75 can never be mistaken for it.
NIFTY_LOT_SIZES = (25, 50, 75, 100, 200)


def read_old_file(path: Path) -> pl.DataFrame:
    """Open the zip and load the CSV with every value as text, so nothing is guessed."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])  # each zip holds exactly one CSV
    # infer_schema=False: read everything as text. truncate_ragged_lines: tolerate uneven lines.
    table = pl.read_csv(raw, infer_schema=False, truncate_ragged_lines=True)
    table = table.rename({name: name.strip() for name in table.columns})  # remove stray spaces
    if "OPTIONTYPE" in table.columns:  # some years spell this column differently
        table = table.rename({"OPTIONTYPE": "OPTION_TYP"})
    return table


def text(column: str) -> pl.Expr:
    """An old column with surrounding spaces removed."""
    return pl.col(column).str.strip_chars()


def number(column: str) -> pl.Expr:
    """An old column converted from text to a decimal number."""
    return text(column).cast(pl.Float64)


def whole_number(column: str) -> pl.Expr:
    """An old column converted from text to a whole number."""
    return number(column).cast(pl.Int64)


def date_value(column: str) -> pl.Expr:
    """Turn text like 05-JUL-2024 into a real date."""
    # One file (14 May 2012) writes the year as "12", so expand two digits to four first.
    return text(column).str.replace(r"-(\d{2})$", "-20${1}").str.to_date("%d-%b-%Y")


def add_lot_size(table: pl.DataFrame) -> pl.DataFrame:
    """Fill NewBrdLotQty (units in one contract) from the traded value.

    traded value = contracts x lot size x price, so lot size = value / (contracts x price).
    For options NSE's traded value uses (strike + premium) as the price.
    For futures the strike is empty, so the price is just the futures price.
    """
    # price per unit; the close is a stand-in for the day's average price, so the result is approximate
    price = pl.col("StrkPric").fill_null(0) + pl.col("ClsPric")
    estimate = pl.col("TtlTrfVal") / (pl.col("TtlTradgVol") * price)

    lots = (
        table.filter((pl.col("TtlTradgVol") > 0) & (pl.col("TtlTrfVal") > 0))  # only traded rows
        .group_by("XpryDt")  # one lot size per expiry (the table holds one trade date)
        .agg(estimate.median().alias("estimate"))  # the median ignores odd rows
        .with_columns(
            # pick the real NIFTY lot size closest to the estimate
            pl.col("estimate")
            .map_elements(lambda x: min(NIFTY_LOT_SIZES, key=lambda lot: abs(lot - x)), return_dtype=pl.Int64)
            .alias("lot")
        )
        # if even the closest size is more than 10% away, leave it empty rather than guess
        .filter((pl.col("estimate") - pl.col("lot")).abs() <= 0.10 * pl.col("lot"))
        .select("XpryDt", pl.col("lot").cast(pl.Int32).alias("NewBrdLotQty"))
    )
    # swap the empty lot column for the calculated one, then restore the column order
    # expiries with no trade that day stay empty
    return table.drop("NewBrdLotQty").join(lots, on="XpryDt", how="left").select(list(NEW_COLUMNS))


def normalize_old(path: Path) -> pl.DataFrame:
    """One old-format file in, a NIFTY-only table in the new format out."""
    old = read_old_file(path)
    # exact match: other indices also start with "NIFTY". This also drops blank lines.
    old = old.filter(text("SYMBOL") == "NIFTY")
    is_option = text("INSTRUMENT") == "OPTIDX"  # everything else for NIFTY is a future

    # how each new column is built from the old file
    values = {
        "TradDt": date_value("TIMESTAMP"),
        "Sgmt": pl.lit("FO"),  # same constant the new files use
        "Src": pl.lit("NSE"),
        "FinInstrmTp": text("INSTRUMENT").replace_strict({"OPTIDX": "IDO", "FUTIDX": "IDF"}),
        "TckrSymb": text("SYMBOL"),
        "XpryDt": date_value("EXPIRY_DT"),
        "FininstrmActlXpryDt": date_value("EXPIRY_DT"),
        # futures have strike 0 and type XX or FF in old files; the new format leaves both empty
        "StrkPric": pl.when(is_option).then(number("STRIKE_PR")),
        "OptnTp": pl.when(is_option).then(text("OPTION_TYP")),
        "OpnPric": number("OPEN"),
        "HghPric": number("HIGH"),
        "LwPric": number("LOW"),
        "ClsPric": number("CLOSE"),
        "SttlmPric": number("SETTLE_PR"),
        "OpnIntrst": whole_number("OPEN_INT"),
        "ChngInOpnIntrst": whole_number("CHG_IN_OI"),
        "TtlTradgVol": whole_number("CONTRACTS"),  # both formats count contracts
        "TtlTrfVal": number("VAL_INLAKH") * 100_000,  # old value is in lakhs of rupees
    }

    # walk through the 34 new columns: use the rule above if there is one, else leave it empty
    new = old.select(
        values.get(name, pl.lit(None)).cast(kind).alias(name) for name, kind in NEW_COLUMNS.items()
    )
    # some 2002-2003 files list every row twice, so drop exact copies
    new = new.unique(maintain_order=True)
    return add_lot_size(new)


# "if this file was run directly", convert the file named on the command line and show it
if __name__ == "__main__":
    table = normalize_old(Path(sys.argv[1]))
    # show only the columns worth checking, busiest contracts first
    shown = table.sort("TtlTradgVol", descending=True).select(
        "XpryDt", "StrkPric", "OptnTp", "ClsPric", "TtlTradgVol", "NewBrdLotQty"
    )
    # ASCII borders: the Windows console cannot print the default box-drawing characters
    with pl.Config(tbl_formatting="ASCII_MARKDOWN", tbl_rows=20, tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        print(shown.head(20))
    print(f"{table.height} NIFTY rows, showing the 20 most traded")
