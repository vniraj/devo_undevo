# devo_undevo

An experimental intraday momentum strategy for NSE stocks, with a backtester, built on
Zerodha's [Kite Connect](https://kite.trade/) API.

> **This strategy loses money in backtests.** It is a learning project, not financial
> advice. The live trading code has only been tested against a simulated broker, never the
> real API. Don't run it with money you can't afford to lose.

## How it works

1. **Score.** At each rebalance, every stock gets a decaying sum of its recent price moves.
2. **Pick.** Everything is sold, then the liquid stocks with the *smallest positive* scores
   are bought, weighted by 1/score, with at most 40% in any one stock. With no positive
   score, the money stays in cash.
3. **Devo/undevo.** Between rebalances, a holding is sold ("undevoted") if it falls 1% from
   its peak, and bought back if it then rises 1% from its low.
4. **Close.** Everything is sold after 15:10 IST. All orders are intraday (MIS).

The daily and external scores (`update_cum_index`, `calculate_nd_index`) are placeholders and
currently have no effect.

## Results

₹100,000 start, 6 stocks, 16-17 January 2023, including estimated charges and an assumed
0.05% slippage per side:

| Minutes between rebalances | Return |
|---|---|
| 5 | -27.1% |
| 15 | -10.4% |
| 30 | -6.2% |
| 60 | -2.2% |

At 5 minutes it also loses about 3% with no trading costs at all. Two days is far too short a
test to judge the idea, but nothing here suggests an edge. An early version of the backtest
showed an 11% profit, which came from ignoring costs and from flaws such as using future prices.

## Setup

Needs Python 3.9 or later.

```
pip install numpy pandas dill kiteconnect jupyter pytest
```

Market data isn't included, so to run a backtest you need a Kite Connect app with access to
historical data. Set your credentials as environment variables, and never put them in the code
or the notebook:

```
KITE_API_KEY=...
KITE_API_SECRET=...
```

Then follow `main.ipynb`, which logs in, downloads the data to `kite_history.pkl` and runs a
backtest. Downloading takes at least 10 minutes for the full list of stocks.

## Running a backtest

Once `kite_history.pkl` exists:

```
python backtest.py --start 2023-01-15 --days 3 --tick 15
```

`python backtest.py --help` lists the other options, including capital, number of stocks and
slippage.

The strategy sees only completed one-minute candles, and orders fill at the open of the next
one. Not modelled: order size against available volume, price bands, shares the broker doesn't
allow for MIS, and stop-losses within a minute. The charges are estimates, so check them
against Zerodha's current rates.

Only open pickle files you created yourself: a pickle can run code when it is loaded.

## Files

| File | Purpose |
|---|---|
| `stock_algo.py` | The strategy and the live trading loop |
| `backtest.py` | Replays historical data in place of the Kite API |
| `main.ipynb` | Login, data download and an example backtest |
| `whitelist.csv`, `blacklist.csv` | Instruments to include and to skip |
| `test_stock_algo.py` | Tests: `python -m pytest` |

## License

MIT, see [LICENSE](LICENSE).
