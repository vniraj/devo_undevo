"""Run with:  python -m pytest"""
import datetime

import numpy as np
import pandas as pd
import pytest

import backtest
import stock_algo
from backtest import kiteHistory, order_charges, run_backtest
from stock_algo import Algorithm, Stock, UnknownOrderState, capped_weights


@pytest.fixture(autouse=True)
def in_temp_folder(tmp_path, monkeypatch):
    """Keep the tests away from the real whitelist and blacklist."""
    monkeypatch.chdir(tmp_path)


def make_kite(prices, symbols=None, missing=(), **kwargs):
    """prices: {token: list of one-minute prices from 9:15}; open == close."""
    symbols = symbols or {t: "S{0}".format(t) for t in prices}
    dump = pd.DataFrame({"instrument_token": list(prices), "tradingsymbol": [symbols[t] for t in prices], "segment": "NSE"})
    dump.to_csv("whitelist.csv", index=False)
    dump.iloc[:0].to_csv("blacklist.csv", index=False)
    history = {}
    for token, series in prices.items():
        index = pd.date_range("2023-01-16 09:15", periods=len(series), freq="min", tz="Asia/Kolkata")
        frame = pd.DataFrame({"open": series, "close": series}, index=index, dtype=float)
        history[token] = frame.drop(index[list(missing)])
    kwargs = {"slippage": 0, "charges": False, **kwargs}
    original = kiteHistory.load_history_from_pickle
    kiteHistory.load_history_from_pickle = lambda self, _: setattr(self, "historical_data", history)
    try:
        return kiteHistory(None, datetime.datetime(2023, 1, 15), 3, dump, history_pickle_file="x", **kwargs)
    finally:
        kiteHistory.load_history_from_pickle = original


def at(kite, minute):
    kite.current_timestamp = pd.Timestamp("2023-01-16 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=minute)


def test_strategy_sees_last_completed_close_and_fills_at_next_open():
    kite = make_kite({1: [100, 110, 120]})
    at(kite, 0)
    assert kite.ltp(1) == {}
    at(kite, 1)
    assert kite.ltp(1)[1]["last_price"] == 100
    stock = Stock(kite, 1, "S1", "NSE")
    assert stock.buy(1000)
    assert stock.bought_for == 110


def test_order_rejected_when_stock_does_not_trade():
    kite = make_kite({1: [100] * 20}, missing=range(2, 12))
    stock = Stock(kite, 1, "S1", "NSE")
    at(kite, 2)
    assert not stock.buy(1000)
    assert stock.units_owned == 0 and kite.rejected == 1


def test_charges_and_slippage_are_paid():
    kite = make_kite({1: [100] * 5}, slippage=0.001, charges=True)
    at(kite, 1)
    stock = Stock(kite, 1, "S1", "NSE")
    stock.devote(10000)
    units = stock.units_owned
    stock.undevote()
    expected = units*0.2 + order_charges("BUY", units*100.1) + order_charges("SELL", units*99.9)
    assert kite.current_balance == pytest.approx(100000 - expected)


def test_stop_loss_then_buy_back():
    kite = make_kite({1: [100, 100, 98, 97, 99, 99]})
    stock = Stock(kite, 1, "S1", "NSE")
    at(kite, 1)
    stock.devote(10000)
    at(kite, 3)
    stock.devo_undevo()   # sees 98
    assert stock.units_owned == 0 and stock.ready_to_buy
    at(kite, 4)
    stock.devo_undevo()   # sees 97, the low
    assert stock.units_owned == 0
    at(kite, 5)
    stock.devo_undevo()   # sees 99, more than 1% up
    assert stock.units_owned > 0 and stock.ready_to_sell


def test_first_price_is_not_a_move():
    stock = Stock(None, 1, "S1", "NSE")
    stock.update_instant_index(100)
    assert stock.cum_instant_index == 0
    stock.update_instant_index(101)
    assert stock.cum_instant_index == pytest.approx(0.01)


def test_weights_are_capped():
    assert capped_weights([1000, 1, 1, 1], 0.4) == pytest.approx([0.4, 0.2, 0.2, 0.2])
    assert capped_weights([1000, 999, 1, 1], 0.4) == pytest.approx([0.4, 0.4, 0.1, 0.1])
    assert capped_weights([5, 1], 0.4) == pytest.approx([0.4, 0.4])  # the rest is cash


def test_non_intraday_series_left_out_and_lists_untouched():
    symbols = {1: "ABB", 2: "MITTAL-BE", 3: "JETAIRWAYS-BZ", 4: "BAJAJ-AUTO", 5: "MCDOWELL-N"}
    kite = make_kite({t: [100] * 3 for t in symbols}, symbols)
    before = open("whitelist.csv").read()
    algo = Algorithm(kite, 2)
    assert [s.trading_symbol for s in algo.market] == ["ABB", "BAJAJ-AUTO", "MCDOWELL-N"]
    assert open("whitelist.csv").read() == before


def test_no_signal_means_cash():
    kite = make_kite({t: [100] * 60 for t in (1, 2, 3)})
    algo = Algorithm(kite, 2)
    at(kite, 40)
    algo.update_indexes()
    algo.instant_invest()
    assert not kite.orders


def test_results_do_not_depend_on_future_prices():
    rng = np.random.default_rng(0)
    paths = {t: 100*np.cumprod(1 + rng.normal(0, 0.001, 375)) for t in range(1, 9)}
    changed = {t: np.where(np.arange(375) > 200, p*rng.uniform(0.5, 2), p) for t, p in paths.items()}
    orders = []
    for prices in (paths, changed):
        kite = make_kite(prices)
        run_backtest(kite, Algorithm(kite, 3, time_tick_minutes=5))
        cutoff = pd.Timestamp("2023-01-16 12:35", tz="Asia/Kolkata")  # minute 200
        orders.append([o for o in kite.orders.values() if o["timestamp"] <= cutoff])
    assert len(orders[0]) > 10
    assert orders[0] == orders[1]


def test_backtest_ends_flat_and_cash_adds_up():
    rng = np.random.default_rng(1)
    kite = make_kite({t: 100*np.cumprod(1 + rng.normal(0, 0.002, 375)) for t in range(1, 9)}, slippage=0.0005, charges=True)
    result = run_backtest(kite, Algorithm(kite, 3, time_tick_minutes=5))
    assert not any(kite.units_owned.values())
    cash = 100000
    for o in kite.orders.values():
        sign = -1 if o["transaction_type"] == "BUY" else 1
        cash += sign*o["filled_quantity"]*o["average_price"] - o["charges"]
    assert result["end_value"].iloc[-1] == pytest.approx(cash)


class FakeLiveKite:
    """Behaves like KiteConnect: string keys, order status looked up separately."""
    VARIETY_REGULAR, PRODUCT_MIS, ORDER_TYPE_MARKET = "regular", "MIS", "MARKET"
    TRANSACTION_TYPE_BUY, TRANSACTION_TYPE_SELL, EXCHANGE_NSE = "BUY", "SELL", "NSE"

    def __init__(self, status="COMPLETE", filled=None):
        self.status, self.filled, self.placed = status, filled, []
        self.price = 100

    def ltp(self, tokens):
        tokens = tokens if isinstance(tokens, list) else [tokens]
        return {str(t): {"last_price": self.price} for t in tokens}

    def quote(self, tokens):
        book = {"buy": [{"price": self.price}], "sell": [{"price": self.price*1.0005}]}
        return {str(t): {"depth": book, "volume": 10**6, "average_price": self.price} for t in tokens}

    def margins(self):
        return {"equity": {"net": 100000, "available": {"live_balance": 100000}}}

    def instruments(self, exchange):
        return [{"instrument_token": t, "tradingsymbol": "S%d" % t, "segment": "NSE"} for t in (1, 2, 3)]

    def place_order(self, **order):
        self.placed.append(order)
        return len(self.placed)

    def cancel_order(self, variety, order_id):
        pass

    def order_history(self, order_id):
        quantity = self.placed[order_id - 1]["quantity"]
        filled = quantity if self.filled is None else self.filled
        return [{"status": self.status, "filled_quantity": filled, "average_price": 101}]


def test_live_partial_fill_is_counted_correctly():
    stock = Stock(FakeLiveKite("CANCELLED", filled=3), 1, "S1", "NSE")
    assert stock.buy(1000)
    assert stock.units_owned == 3


def test_live_rejected_order_buys_nothing():
    stock = Stock(FakeLiveKite("REJECTED", filled=0), 1, "S1", "NSE")
    assert not stock.buy(1000)
    assert stock.units_owned == 0


def test_live_order_that_never_finishes_stops_trading(monkeypatch):
    monkeypatch.setattr(stock_algo.time, "sleep", lambda s: None)
    monkeypatch.setattr(stock_algo, "ORDER_TIMEOUT", 0)
    clock = iter(range(1000))
    monkeypatch.setattr(stock_algo.time, "monotonic", lambda: next(clock))
    with pytest.raises(UnknownOrderState):
        Stock(FakeLiveKite("OPEN", filled=0), 1, "S1", "NSE").buy(1000)


def test_live_loop_rebalances_on_schedule_and_closes(monkeypatch):
    pd.DataFrame({"instrument_token": [1, 2, 3]}).to_csv("whitelist.csv")  # old format, with index
    pd.DataFrame({"instrument_token": [9]}).to_csv("blacklist.csv")
    kite = FakeLiveKite()
    clock = [0.0]
    monkeypatch.setattr(stock_algo.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(stock_algo.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    algo = Algorithm(kite, 2, time_tick_minutes=1)
    assert "Unnamed" not in open("whitelist.csv").read()

    rebalances, stop_checks = [], []
    real_invest, real_check = algo.instant_invest, algo.check_stop_losses
    monkeypatch.setattr(algo, "instant_invest", lambda: (rebalances.append(clock[0]), real_invest()))
    monkeypatch.setattr(algo, "check_stop_losses", lambda: (stop_checks.append(clock[0]), real_check()))
    monkeypatch.setattr(algo, "is_daytime", lambda: clock[0] < 300)
    original_ltp = kite.ltp
    def rising_ltp(tokens):
        kite.price = 100 + clock[0]/100
        return original_ltp(tokens)
    kite.ltp = rising_ltp

    algo.day_cycle()
    assert 4 <= len(rebalances) <= 5
    assert len(stop_checks) > 200
    assert kite.placed and not algo.active_investments
    net = sum(o["quantity"] * (1 if o["transaction_type"] == "BUY" else -1) for o in kite.placed)
    assert net == 0
