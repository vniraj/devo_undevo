"""Backtest the strategy in stock_algo.py on one-minute candles.

Run with:  python backtest.py            (see --help for options)

How prices are treated, so that no future information is used:
  - the strategy sees the close of the last *completed* candle
  - an order fills at the open of the next candle, plus slippage; if the stock does
    not trade within MAX_FILL_DELAY the order is rejected
  - every order pays Zerodha's intraday equity charges

Not modelled: order size against the volume available, tick sizes, price bands,
broker lists of shares not allowed for MIS, and stop-losses inside a minute.
"""
import argparse
import datetime
import os
import time

import dill
import numpy as np
import pandas as pd

MINUTE = 60 * 10**9          # in nanoseconds, like the timestamps below
MAX_FILL_DELAY = 5 * MINUTE
SLIPPAGE = 0.0005            # assumed cost per side of spread and impact: 0.05%
FORCED_EXIT_PENALTY = 0.01   # assumed loss when a holding can't be sold by the close

LIQUID_WINDOW = 30           # a stock is liquid if it traded in at least
LIQUID_FRACTION = 0.9        # this fraction of the last LIQUID_WINDOW market minutes

CANDLE_COLUMNS = ['date', 'open', 'high', 'low', 'close', 'volume']


def order_charges(transaction_type, value):
    """Zerodha NSE intraday equity charges in rupees. Check against current rates."""
    brokerage = min(0.0003 * value, 20)
    exchange = 0.0000297 * value
    sebi = 0.000001 * value
    gst = 0.18 * (brokerage + exchange + sebi)
    stt = 0.00025 * value if transaction_type == 'SELL' else 0
    stamp = 0.00003 * value if transaction_type == 'BUY' else 0
    return brokerage + exchange + sebi + gst + stt + stamp


class kiteHistory:
    """Stands in for a KiteConnect object, replaying historical data."""
    is_backtest = True

    VARIETY_REGULAR = 'regular'
    EXCHANGE_NSE = 'NSE'
    EXCHANGE_MCX = 'MCX'
    EXCHANGE_CDS = 'CDS'
    TRANSACTION_TYPE_BUY = 'BUY'
    TRANSACTION_TYPE_SELL = 'SELL'
    ORDER_TYPE_MARKET = 'MARKET'
    PRODUCT_MIS = 'MIS'

    def __init__(self, kite_object, initial_date, n_days, instrument_dump, initial_balance=100000,
                 history_pickle_file=None, slippage=SLIPPAGE, charges=True):
        self.current_date = initial_date
        self.current_timestamp = pd.Timestamp(year=initial_date.year, month=initial_date.month, day=initial_date.day, hour=9, minute=15).tz_localize('Asia/Kolkata')
        self.n_days = n_days
        self.instrument_dump = instrument_dump
        self.current_balance = initial_balance
        self.slippage = slippage
        self.charges = charges
        self.kite = kite_object
        self.historical_data = {}
        if history_pickle_file is not None:
            self.load_history_from_pickle(history_pickle_file)
        else:
            self.fetch_historical_data()
        self._prepare()
        self.setup_ownership_data()

    # ---- data ----

    def load_history_from_pickle(self, history_pickle_file):
        # Only load files you made yourself: a pickle can run code when it is opened
        with open(history_pickle_file, 'rb') as f:
            self.historical_data = dill.load(f)

    def save_history(self, history_pickle_file):
        with open(history_pickle_file, 'wb') as f:
            dill.dump(self.historical_data, f)

    def fetch_historical_data(self):
        start = pd.Timestamp(self.current_date)
        end = start + pd.Timedelta(days=self.n_days)
        for token in self.instrument_dump['instrument_token']:
            try:
                candles = []
                chunk_start = start
                while chunk_start < end:  # Kite returns at most 60 days of minute data at once
                    chunk_end = min(chunk_start + pd.Timedelta(days=59), end)
                    candles += self.kite.historical_data(token, chunk_start.to_pydatetime(), chunk_end.to_pydatetime(), 'minute')
                    chunk_start = chunk_end
                    time.sleep(0.35)  # Kite allows about 3 requests per second
                data = pd.DataFrame(candles, columns=CANDLE_COLUMNS).rename(columns={'date': 'timestamp'}).set_index('timestamp')
                self.historical_data[token] = data[~data.index.duplicated()].sort_index()
            except Exception as e:
                print("Error fetching data for token: ", token, " Error: ", e)

    def _prepare(self):
        """Keep instruments that have data, as numpy arrays for speed."""
        wanted = set(self.instrument_dump['instrument_token'])
        self.historical_data = {t: d for t, d in self.historical_data.items() if t in wanted and len(d) > 0}
        self.instrument_dump = self.instrument_dump[self.instrument_dump['instrument_token'].isin(self.historical_data.keys())]
        if not self.historical_data:
            raise ValueError("No historical data for these instruments")
        self._token_of = dict(zip(self.instrument_dump['tradingsymbol'], self.instrument_dump['instrument_token']))
        self._times = {t: d.index.as_unit('ns').asi8 for t, d in self.historical_data.items()}
        self._open = {t: d['open'].to_numpy() for t, d in self.historical_data.items()}
        self._close = {t: d['close'].to_numpy() for t, d in self.historical_data.items()}
        self._market_minutes = np.unique(np.concatenate(list(self._times.values())))

    def trading_days(self):
        """Dates with data, from initial_date up to n_days calendar days later."""
        minutes = pd.DatetimeIndex(self._market_minutes, tz='UTC').tz_convert('Asia/Kolkata')
        first = pd.Timestamp(self.current_date).date()
        last = first + datetime.timedelta(days=self.n_days)
        return [d for d in sorted(set(minutes.date)) if first <= d < last]

    # ---- the parts of KiteConnect that the strategy uses ----

    def instruments(self, exchange='NSE'):
        #MAKE THIS PROPER LATER
        return self.instrument_dump

    def setup_ownership_data(self):
        """Clear holdings and the record of orders."""
        self.units_owned = {token: 0 for token in self.instrument_dump['instrument_token']}
        self.orders = {}
        self.rejected = 0
        self.traded_value = 0
        self.total_charges = 0
        self.total_slippage = 0

    def _last_price(self, token):
        """Close of the last completed candle, or None before the first one."""
        i = np.searchsorted(self._times[token], self.current_timestamp.value - MINUTE, side='right') - 1
        return float(self._close[token][i]) if i >= 0 else None

    def ltp(self, instruments):
        if not isinstance(instruments, (list, tuple)):
            instruments = [instruments]
        prices = {token: self._last_price(token) for token in instruments}
        return {token: {"last_price": price} for token, price in prices.items() if price is not None}

    def is_liquid(self, token):
        """Has the stock traded in most of the recent market minutes? Uses past data only."""
        now = self.current_timestamp.value
        end = np.searchsorted(self._market_minutes, now - MINUTE, side='right')
        if end < LIQUID_WINDOW:
            return False
        start = self._market_minutes[end - LIQUID_WINDOW]
        times = self._times[token]
        traded = np.searchsorted(times, now - MINUTE, side='right') - np.searchsorted(times, start, side='left')
        return traded >= LIQUID_FRACTION * LIQUID_WINDOW

    def margins(self):
        stock_value = sum(units * self._last_price(token) for token, units in self.units_owned.items() if units > 0)
        return {"equity": {"cash": self.current_balance,
                           "net": self.current_balance + stock_value,
                           "available": {"live_balance": self.current_balance}}}

    def place_order(self, transaction_type, quantity, order_type, product, variety, exchange,
                    tradingsymbol):
        try:
            return self._fill_order(transaction_type, quantity, tradingsymbol)
        except Exception:
            self.rejected += 1
            raise

    def _fill_order(self, transaction_type, quantity, tradingsymbol):
        if quantity <= 0:
            raise ValueError("Quantity must be positive")
        token = self._token_of[tradingsymbol]
        now = self.current_timestamp.value
        i = np.searchsorted(self._times[token], now, side='left')
        if i == len(self._times[token]) or self._times[token][i] - now > MAX_FILL_DELAY:
            raise RuntimeError("No trades in {0} to fill the order".format(tradingsymbol))
        price = float(self._open[token][i])
        return self._settle(token, transaction_type, quantity, price, self.slippage)

    def _settle(self, token, transaction_type, quantity, market_price, slippage):
        buying = transaction_type == self.TRANSACTION_TYPE_BUY
        price = market_price * (1 + slippage if buying else 1 - slippage)
        value = price * quantity
        charges = order_charges(transaction_type, value) if self.charges else 0
        if buying:
            if value + charges > self.current_balance:
                raise RuntimeError("Insufficient Balance: {0:.2f} Required: {1:.2f}".format(self.current_balance, value + charges))
            self.units_owned[token] += quantity
            self.current_balance -= value + charges
        else:
            if quantity > self.units_owned[token]:
                raise RuntimeError("Insufficient Quantity: {0} Required: {1}".format(self.units_owned[token], quantity))
            self.units_owned[token] -= quantity
            self.current_balance += value - charges

        self.traded_value += value
        self.total_charges += charges
        self.total_slippage += abs(price - market_price) * quantity
        order_id = len(self.orders) + 1
        self.orders[order_id] = {"order_id": order_id, "status": "COMPLETE", "instrument_token": token,
                                 "timestamp": self.current_timestamp, "transaction_type": transaction_type,
                                 "filled_quantity": quantity, "average_price": price, "charges": charges}
        return order_id

    def order_history(self, order_id):
        return [self.orders[order_id]]

    def force_exit(self, token):
        """Close a holding that could not be sold in the market, at a penalty."""
        self._settle(token, self.TRANSACTION_TYPE_SELL, self.units_owned[token], self._last_price(token), FORCED_EXIT_PENALTY)


def run_backtest(kite, algo, use_alt_index=False):
    """Run the strategy over every trading day. Returns one row per day."""
    rows = []
    for day in kite.trading_days():
        opening = pd.Timestamp(day).tz_localize('Asia/Kolkata') + pd.Timedelta(hours=9, minutes=15)
        start_value = kite.margins()["equity"]["net"]
        before = (len(kite.orders), kite.rejected, kite.traded_value, kite.total_charges, kite.total_slippage)
        forced = 0

        for minute in range(375):  # 9:15 to 15:29
            kite.current_timestamp = opening + pd.Timedelta(minutes=minute)
            if not algo.is_daytime(kite.current_timestamp):
                if algo.close_all():
                    break
                continue
            if minute == 0:
                algo.day_init_invest()
            if minute % algo.time_tick_minutes == 0:
                algo.update_indexes()
                algo.instant_invest(use_alt_index=use_alt_index)
            else:
                algo.check_stop_losses()

        for stock in algo.active_investments:
            kite.force_exit(stock.token)
            stock.units_owned = 0
            stock.undevote()
            forced += 1
        algo.active_investments = []

        end_value = kite.margins()["equity"]["net"]
        after = (len(kite.orders), kite.rejected, kite.traded_value, kite.total_charges, kite.total_slippage)
        orders, rejected, traded, charges, slippage = (a - b for a, b in zip(after, before))
        rows.append({"date": day, "end_value": end_value, "return_%": 100*(end_value/start_value - 1),
                     "orders": orders, "rejected": rejected, "forced_exits": forced,
                     "traded_value": traded, "charges": charges, "slippage": slippage,
                     "pnl_before_costs": end_value - start_value + charges + slippage})
    return pd.DataFrame(rows)


def main():
    import stock_algo

    parser = argparse.ArgumentParser(description="Backtest the devo_undevo strategy")
    parser.add_argument('--history', default='kite_history.pkl')
    parser.add_argument('--start', default='2023-01-15', help="first date, YYYY-MM-DD")
    parser.add_argument('--days', type=int, default=3, help="calendar days to cover")
    parser.add_argument('--capital', type=float, default=100000)
    parser.add_argument('--stocks', type=int, default=6, help="stocks held at once")
    parser.add_argument('--tick', type=int, default=5, help="minutes between rebalances")
    parser.add_argument('--slippage', type=float, default=SLIPPAGE, help="fraction lost per side")
    parser.add_argument('--no-charges', action='store_true', help="leave out brokerage and taxes")
    parser.add_argument('--verbose', action='store_true', help="print every order")
    args = parser.parse_args()

    if not os.path.exists(args.history):
        raise SystemExit("{0} not found. Download the data first: see README.md".format(args.history))

    stock_algo.VERBOSE = args.verbose
    kite = kiteHistory(None, datetime.datetime.fromisoformat(args.start), args.days, pd.read_csv("whitelist.csv"),
                       initial_balance=args.capital, history_pickle_file=args.history,
                       slippage=args.slippage, charges=not args.no_charges)
    algo = stock_algo.Algorithm(kite, args.stocks, time_tick_minutes=args.tick)
    result = run_backtest(kite, algo)
    if result.empty:
        raise SystemExit("No data between those dates")

    print(result.round(2).to_string(index=False))
    final = result["end_value"].iloc[-1]
    print("\nStart {0:,.0f}  End {1:,.0f}  Return {2:+.2f}%".format(args.capital, final, 100*(final/args.capital - 1)))
    print("Before costs {0:+,.0f}  Charges {1:,.0f}  Slippage {2:,.0f}  Stocks in universe {3}".format(
        result["pnl_before_costs"].sum(), kite.total_charges, kite.total_slippage, len(algo.market)))


if __name__ == "__main__":
    main()
