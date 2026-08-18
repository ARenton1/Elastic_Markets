"""Real market data: tickers, sectors, prices, volumes and log returns.

Deliberately thin. The only judgement calls here are the ticker list and the
order in which incomplete data is dropped, and both are commented below.
"""

import os

import numpy as np
import pandas as pd

# Forty US large caps across eight GICS sectors, five per sector. Every name was
# already listed well before 2005, which is the start of our sample: if we had
# picked today's largest companies we would be selecting on having survived and
# grown, and the contact map would inherit that survivorship bias.
TICKERS = {
    "AAPL": "Information Technology",
    "MSFT": "Information Technology",
    "INTC": "Information Technology",
    "CSCO": "Information Technology",
    "ORCL": "Information Technology",
    "JNJ": "Health Care",
    "PFE": "Health Care",
    "MRK": "Health Care",
    "ABT": "Health Care",
    "UNH": "Health Care",
    "JPM": "Financials",
    "BAC": "Financials",
    "WFC": "Financials",
    "GS": "Financials",
    "AXP": "Financials",
    "XOM": "Energy",
    "CVX": "Energy",
    "COP": "Energy",
    "SLB": "Energy",
    "OXY": "Energy",
    "PG": "Consumer Staples",
    "KO": "Consumer Staples",
    "PEP": "Consumer Staples",
    "WMT": "Consumer Staples",
    "CL": "Consumer Staples",
    "HD": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "LOW": "Consumer Discretionary",
    "TGT": "Consumer Discretionary",
    "BA": "Industrials",
    "CAT": "Industrials",
    "GE": "Industrials",
    "HON": "Industrials",
    "UPS": "Industrials",
    "DUK": "Utilities",
    "SO": "Utilities",
    "D": "Utilities",
    "AEP": "Utilities",
    "EXC": "Utilities",
}

DEFAULT_START = "2005-01-01"
DEFAULT_END = "2026-08-01"


def cache_paths(cache_dir="data"):
    """Where the two cached CSVs live."""
    return (os.path.join(cache_dir, "prices.csv"),
            os.path.join(cache_dir, "volumes.csv"))


def extract_field(raw, field):
    """Pull one field out of whatever shape yfinance handed back.

    yf.download returns MultiIndex columns (field, ticker) for several tickers
    but flat columns for a single one, so both shapes have to be handled or the
    script breaks the first time someone runs it on one name.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        return raw[field].copy()
    return raw[[field]].copy()


def read_cache(cache_dir):
    """Cached prices and volumes if both are on disk, otherwise None."""
    price_path, volume_path = cache_paths(cache_dir)
    if not (os.path.exists(price_path) and os.path.exists(volume_path)):
        return None
    print("  using cached market data in %s/" % cache_dir)
    return (pd.read_csv(price_path, index_col=0, parse_dates=True),
            pd.read_csv(volume_path, index_col=0, parse_dates=True))


def download_market_data(tickers, start=DEFAULT_START, end=DEFAULT_END, cache_dir="data"):
    """Download adjusted closes and volumes once, then serve them from disk.

    yfinance is imported inside the function, not at the top of the module, so
    that the entire synthetic pipeline (and the test suite) runs with no network
    connection and no yfinance installed.
    """
    cached = read_cache(cache_dir)
    if cached is not None:
        return cached

    import yfinance as yf

    print("  downloading %d tickers from %s to %s ..." % (len(tickers), start, end))
    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=True,
                      progress=False, threads=False)

    # Fail loudly. A silent download failure would flow straight through into
    # results tables that look perfectly reasonable and are entirely fictional.
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no rows -- check the connection "
                           "or the ticker list before trusting anything below")

    prices = extract_field(raw, "Close")
    volumes = extract_field(raw, "Volume")
    write_cache(prices, volumes, cache_dir)
    return prices, volumes


def write_cache(prices, volumes, cache_dir):
    """Save both panels so the network is hit at most once per machine."""
    price_path, volume_path = cache_paths(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    prices.to_csv(price_path)
    volumes.to_csv(volume_path)
    print("  downloaded %d rows, cached to %s/" % (len(prices), cache_dir))


def download_prices(tickers, start=DEFAULT_START, end=DEFAULT_END, cache_dir="data"):
    """Just the adjusted closes, for the scripts that never look at volume."""
    prices, _ = download_market_data(tickers, start=start, end=end, cache_dir=cache_dir)
    return prices


def log_returns(prices, min_fraction=0.98):
    """Log returns of a price panel, dropping thin columns before thin rows.

    Log returns (Eq. 6) rather than simple returns because they add over time
    and are close to symmetric, which suits a Gaussian/harmonic model far better.

    The ORDER matters: columns first, then rows. Dropping incomplete rows first
    would throw away every day before the last ticker listed -- one late name
    could delete most of the sample.
    """
    complete_enough = prices.notna().mean() >= min_fraction
    dropped = list(prices.columns[~complete_enough])
    if dropped:
        print("  dropped %d ticker(s) with short history: %s" % (len(dropped), dropped))

    prices = prices.loc[:, complete_enough].dropna()
    returns = np.log(prices / prices.shift(1))
    return returns.dropna()


def sector_list(tickers, sectors=None):
    """Sector label of each ticker, in the same order as the columns."""
    if sectors is None:
        sectors = TICKERS
    return [sectors[t] for t in tickers]


def load_real_returns(start=DEFAULT_START, end=DEFAULT_END, cache_dir="data"):
    """One call for the scripts: returns, tickers and sector labels, aligned.

    Returned as a dict with the same keys as synthetic.make_synthetic_dataset,
    so a script can swap one for the other without touching anything else.
    """
    prices, volumes = download_market_data(sorted(TICKERS), start=start, end=end,
                                           cache_dir=cache_dir)
    returns = log_returns(prices)
    tickers = list(returns.columns)
    return {
        "returns": returns,
        "prices": prices[tickers],
        "volumes": volumes[tickers],
        "tickers": tickers,
        "sectors": {t: TICKERS[t] for t in tickers},
    }
