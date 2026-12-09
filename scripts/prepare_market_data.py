"""Prepare the market data: daily realized volatility of the S&P 500.

Source: copies of the Oxford-Man Realized Library (discontinued in 2022) in the CRAN
package dccmidas 0.1.3. Downloads the package once into data/downloads/ and writes
data/sp500_realized_volatility.csv (square root of the realized variance from 5-minute
returns, one value per trading day).

Run from the repository root:  venv/bin/python scripts/prepare_market_data.py
"""

import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

DATA = Path("data")
DOWNLOADS = DATA / "downloads"
URL = "https://cran.r-project.org/src/contrib/dccmidas_0.1.3.tar.gz"
TRAINING_END = pd.Timestamp("2013-12-31")  # only for the summary printed below


def r_attributes(r_object):
    """Attributes of a parsed R object as {name: parsed value}."""
    attributes, node = {}, r_object.attributes
    while node is not None and node.value:
        tag = (
            node.tag.referenced_object
            if node.tag.referenced_object is not None
            else node.tag
        )
        attributes[tag.value.value.decode()] = node.value[0]
        node = node.value[1] if len(node.value) > 1 else None
    return attributes


def read_xts(path):
    """An R xts object from an .rda file as a pandas DataFrame indexed by date."""
    xts = rdata.parser.parse_file(path).object.value[0]
    attributes = r_attributes(xts)
    rows, columns = (int(n) for n in attributes["dim"].value)
    names = [name.value.decode() for name in attributes["dimnames"].value[1].value]
    values = (
        np.asarray(xts.value, dtype=float).reshape(columns, rows).T
    )  # R stores column by column
    dates = pd.to_datetime(
        np.asarray(attributes["index"].value, dtype=float), unit="s"
    ).normalize()
    return pd.DataFrame(values, index=pd.Index(dates, name="date"), columns=names)


def main():
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    archive = DOWNLOADS / "dccmidas_0.1.3.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as package:
        # regular files only, no links or special files
        package.extractall(DOWNLOADS, filter="data")

    frame = read_xts(DOWNLOADS / "dccmidas" / "data" / "sp500.rda")
    # daily, from 5-minute returns
    realized_volatility = np.sqrt(frame["rv5"]).rename("realized_volatility")
    gaps = realized_volatility.index.to_series().diff().dt.days
    print(
        f"S&P 500: {len(realized_volatility)} days, {realized_volatility.index[0].date()} "
        f"to {realized_volatility.index[-1].date()}; missing {realized_volatility.isna().sum()}, "
        f"non-positive {(realized_volatility <= 0).sum()}, longest gap {gaps.max():.0f} days; "
        f"training {(realized_volatility.index <= TRAINING_END).sum()}, "
        f"test {(realized_volatility.index > TRAINING_END).sum()}"
    )
    realized_volatility.to_csv(DATA / "sp500_realized_volatility.csv")
    print(f"written: {DATA / 'sp500_realized_volatility.csv'}")


if __name__ == "__main__":
    main()
