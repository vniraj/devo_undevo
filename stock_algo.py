import re
import time

import numpy as np
import pandas as pd


alpha = 0.0   # weight of nd_index (outside sources)
beta = 0.05   # weight of cum_index (daily history)
gamma = 0.8   # decay of the cumulative indexes
rho = 0.6

BUFFER = 100          # cash (Rs) never invested
COST_BUFFER = 0.002   # fraction of each buy kept back for charges and price moves
MAX_WEIGHT = 0.4      # most of the portfolio that one stock may take
STOP_LOSS = 0.01      # sell after this fall from the peak
REBUY_RISE = 0.01     # buy back after this rise from the low

QUOTE_CHUNK = 500     # instruments per quote request
QUOTE_PAUSE = 1.0     # seconds between quote requests (Kite allows about 1 per second)
MAX_SPREAD = 0.001    # live liquidity check: widest bid-ask spread accepted
MIN_TURNOVER = 1e7    # live liquidity check: least value (Rs) traded so far today

ORDER_TIMEOUT = 15    # seconds to wait for an order to complete

VERBOSE = True

# NSE symbols ending in a two-character series (-BE, -BZ, -SM, -GB, ...) are not
# ordinary EQ shares and cannot be traded intraday (MIS).
# Names such as BAJAJ-AUTO or MCDOWELL-N do not match.
NON_INTRADAY_SERIES = re.compile(r"-[A-Z0-9]{2}$")


def log(message):
    if VERBOSE:
        print(message)


class UnknownOrderState(Exception):
    """An order may or may not have executed, so our unit counts can't be trusted."""


class Stock:
    def __init__(self, kiteobject, stock_token, trading_symbol, exchange):
        self.kite = kiteobject
        self.token = stock_token
        self.trading_symbol = trading_symbol
        self.exchange = exchange

        self.amount_devoted = 0
        self.amount_devoted_leftover = 0  # the part of amount_devoted held as cash
        self.devoted = False
        self.ready_to_sell = False
        self.ready_to_buy = False
        self.units_owned = 0
        self.max_amount = -np.inf
        self.min_amount = np.inf

        self.cum_index = 0  # past history index
        self.alt_index = 0
        self.cum_instant_index = 0  # cumulative local history index
        self.alt_instant_index = 0
        self.nd_index = 0  # outside sources

        self.period_end_price = 0

    def get_stock_price(self):
        quote = self.kite.ltp(self.token)
        # Kite's JSON response has string keys, even when asked for an integer token
        entry = quote.get(self.token) or quote.get(str(self.token))
        if not entry:
            raise ValueError("No price available for {0}".format(self.trading_symbol))
        return entry['last_price']

    def _execute(self, transaction_type, quantity):
        """Place a market order and wait for it. Returns (units filled, average price)."""
        try:
            order_id = self.kite.place_order(
                variety=self.kite.VARIETY_REGULAR,
                exchange=self.exchange,
                tradingsymbol=self.trading_symbol,
                transaction_type=transaction_type,
                quantity=int(quantity),
                product=self.kite.PRODUCT_MIS,
                order_type=self.kite.ORDER_TYPE_MARKET)
        except Exception as e:
            # A connection failure doesn't tell us whether the order got through.
            # Retrying could sell twice, so stop instead.
            if (type(e).__module__.split('.')[0] in ('requests', 'urllib3')
                    or type(e).__name__ in ('NetworkException', 'DataException')):
                raise UnknownOrderState("{0} {1}: {2}".format(transaction_type, self.trading_symbol, e)) from e
            raise

        order = self._wait_for_order(order_id, ORDER_TIMEOUT)
        if order is None:
            try:
                self.kite.cancel_order(variety=self.kite.VARIETY_REGULAR, order_id=order_id)
            except Exception as e:
                log("Could not cancel order {0}: {1}".format(order_id, e))
            order = self._wait_for_order(order_id, 5)
        if order is None:
            raise UnknownOrderState("{0} {1}, order id {2}".format(transaction_type, self.trading_symbol, order_id))

        filled = int(order.get('filled_quantity') or 0)
        if filled == 0:
            raise RuntimeError("order {0} {1}: {2}".format(order_id, order['status'], order.get('status_message')))
        log("kite: {0} {1} Qty: {2} Price: {3:.2f} orderid {4}".format(
            transaction_type, self.trading_symbol, filled, order['average_price'], order_id))
        return filled, order['average_price']

    def _wait_for_order(self, order_id, timeout):
        """Return the finished order, or None if it is still open after timeout seconds."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                order = self.kite.order_history(order_id)[-1]
                if order['status'] in ('COMPLETE', 'REJECTED', 'CANCELLED'):
                    return order
            except Exception as e:
                log("Could not read order {0}: {1}".format(order_id, e))
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.5)

    def _sell_units(self, units):
        filled, price = self._execute(self.kite.TRANSACTION_TYPE_SELL, units)
        self.units_owned -= filled
        self.amount_devoted_leftover += price * filled

    def buy(self, amount):
        """Buy up to `amount` rupees of the stock. Returns True if any units were bought."""
        try:
            units = int(amount / (self.get_stock_price() * (1 + COST_BUFFER)))
            if units <= 0:
                log("Not enough funds to buy {0}".format(self.trading_symbol))
                return False
            filled, price = self._execute(self.kite.TRANSACTION_TYPE_BUY, units)
        except UnknownOrderState:
            raise
        except Exception as e:
            log("Kite Order Failed: BUY {0}: {1}".format(self.trading_symbol, e))
            return False
        self.units_owned += filled
        self.amount_devoted_leftover -= price * filled
        self.bought_for = price
        return True

    def sell(self, amount):
        """Sell about `amount` rupees of the stock, never more than is owned."""
        try:
            units = min(int(amount / self.get_stock_price()), self.units_owned)
            if units <= 0:
                return False
            self._sell_units(units)
        except UnknownOrderState:
            raise
        except Exception as e:
            log("Kite Order Failed: SELL {0}: {1}".format(self.trading_symbol, e))
            return False
        return True

    def sell_all(self):
        """Returns True once no units are left."""
        if self.units_owned > 0:
            try:
                self._sell_units(self.units_owned)
            except UnknownOrderState:
                raise
            except Exception as e:
                log("Kite Order Failed: SELL {0}: {1}".format(self.trading_symbol, e))
        return self.units_owned == 0

    def devote(self, amount):
        """Set aside `amount` rupees for this stock and buy it. Returns True if bought."""
        log("Devoting {0:.2f} to {1}".format(amount, self.trading_symbol))
        self.amount_devoted = amount
        self.amount_devoted_leftover = amount
        if not self.buy(amount):
            self.amount_devoted = 0
            self.amount_devoted_leftover = 0
            return False
        self.devoted = True
        self.ready_to_sell = True
        self.ready_to_buy = False
        self.max_amount = self.bought_for
        self.min_amount = self.bought_for
        return True

    def undevote(self):
        """Sell everything and release the money. Returns False if units remain unsold."""
        if not self.sell_all():
            return False
        self.amount_devoted = 0
        self.amount_devoted_leftover = 0
        self.devoted = False
        self.ready_to_sell = False
        self.ready_to_buy = False
        self.max_amount = -np.inf
        self.min_amount = np.inf
        return True

    def devo_undevo(self, current_price=None):
        """Stop-loss: sell on a fall from the peak, buy back on a rise from the low."""
        if not self.devoted:
            raise RuntimeError("{0} is not devoted".format(self.trading_symbol))
        if current_price is None:
            current_price = self.get_stock_price()

        if self.ready_to_sell:
            self.max_amount = max(self.max_amount, current_price)
            if current_price < (1 - STOP_LOSS) * self.max_amount and self.sell_all():
                self.ready_to_sell = False
                self.ready_to_buy = True
                self.min_amount = current_price
                log("Stoploss activated for {0}".format(self.trading_symbol))
        elif self.ready_to_buy:
            self.min_amount = min(self.min_amount, current_price)
            if current_price > (1 + REBUY_RISE) * self.min_amount:
                # amount_devoted_leftover holds the proceeds of the stop-loss sale
                if self.buy(self.amount_devoted_leftover):
                    self.ready_to_sell = True
                    self.ready_to_buy = False
                    self.max_amount = current_price
                    log("Stoploss deactivated for {0}".format(self.trading_symbol))
                else:
                    self.min_amount = current_price  # wait for another rise, don't spam orders

        self.amount_devoted = self.amount_devoted_leftover + current_price * self.units_owned

    def calculate_nd_index(self):
        #ADD FUNCTION TO CALCULATE ND INDEX
        self.nd_index = 0

    def update_cum_index(self):
        #ADD FUNCTION TO CALCULATE CUM INDEX (Something like a 10 day moving average)
        yesterday_end_price = 0
        yesterday_start_price = 0
        if yesterday_start_price != 0:
            delta = (yesterday_end_price - yesterday_start_price)/yesterday_start_price
        else:
            delta = 0

        self.alt_index = -self.cum_index*rho + delta
        self.cum_index = self.cum_index*gamma + delta

    def update_instant_index(self, current_price=None):
        if current_price is None:
            try:
                current_price = self.get_stock_price()
            except ValueError:
                return  # has not traded yet

        # The first price has nothing to be compared with, so it is not a move
        if self.period_end_price != 0:
            delta = (current_price - self.period_end_price)/self.period_end_price
        else:
            delta = 0

        self.alt_instant_index = -self.cum_instant_index*rho + delta
        self.cum_instant_index = self.cum_instant_index*gamma + delta
        self.period_end_price = current_price


def capped_weights(weights, cap):
    """Normalise weights to sum to 1 with none above cap, sharing out the excess.

    If there are too few stocks to reach 1 under the cap, the rest stays in cash.
    """
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    if len(weights) * cap <= 1:
        return np.full(len(weights), cap)
    capped = np.zeros(len(weights), dtype=bool)
    while (weights > cap + 1e-12).any():
        capped |= weights > cap
        weights[capped] = cap
        free = ~capped
        weights[free] *= (1 - cap * capped.sum()) / weights[free].sum()
    return weights


class Algorithm:
    def __init__(self, kite_object, n_portfolio, exchange_name="NSE", time_tick_minutes=1):
        self.kite = kite_object
        self.is_backtest = getattr(kite_object, 'is_backtest', False)

        self.exchange_name = exchange_name

        if exchange_name == "CDS":
            self.exchange = self.kite.EXCHANGE_CDS
        elif exchange_name == "MCX":
            self.exchange = self.kite.EXCHANGE_MCX
        elif exchange_name == "NSE":
            self.exchange = self.kite.EXCHANGE_NSE
        else:
            raise ValueError("Invalid exchange name")

        self.market = []
        self.active_investments = []
        self.time_tick_minutes = time_tick_minutes
        self.n_portfolio = n_portfolio
        self.market_list()  # list the stocks in market

    def get_prices(self, tokens):
        """Return {token: last price}, leaving out instruments that have no price."""
        tokens = list(tokens)
        prices = {}
        for start in range(0, len(tokens), QUOTE_CHUNK):
            if start > 0 and not self.is_backtest:
                time.sleep(QUOTE_PAUSE)
            chunk = tokens[start:start + QUOTE_CHUNK]
            quote = self.kite.ltp(chunk)
            for token in chunk:
                entry = quote.get(token) or quote.get(str(token))
                if entry and entry['last_price'] > 0:
                    prices[token] = entry['last_price']
        return prices

    def market_list(self):
        instrument_df = pd.DataFrame(self.kite.instruments(exchange=self.exchange_name))
        # drop the index columns that earlier versions added on every run
        whitelist = pd.read_csv("whitelist.csv").filter(regex=r"^(?!Unnamed)")
        blacklist = pd.read_csv("blacklist.csv").filter(regex=r"^(?!Unnamed)")
        whitelisted = set(whitelist['instrument_token'])
        blacklisted = set(blacklist['instrument_token'])

        known = instrument_df['instrument_token'].isin(whitelisted | blacklisted)
        in_segment = instrument_df['segment'] == self.exchange_name
        candidates = instrument_df[~known & in_segment]
        # If this raises, nothing is saved, so a network error can't blacklist a stock
        prices = self.get_prices(candidates['instrument_token'])
        good = candidates['instrument_token'].map(lambda t: prices.get(t, 0) > 1).astype(bool)
        whitelist_add = candidates[good]
        blacklist_add = pd.concat([instrument_df[~known & ~in_segment], candidates[~good]])

        tradable = (set(whitelist_add['instrument_token']) | whitelisted) - blacklisted
        for row in instrument_df.itertuples(index=False):
            if row.instrument_token not in tradable:
                continue
            if self.exchange_name == "NSE" and NON_INTRADAY_SERIES.search(str(row.tradingsymbol)):
                continue
            self.market.append(Stock(self.kite, row.instrument_token, row.tradingsymbol, self.exchange))

        if not self.is_backtest:  # a backtest must not change the live lists
            pd.concat([whitelist, whitelist_add]).to_csv("whitelist.csv", index=False)
            pd.concat([blacklist, blacklist_add]).to_csv("blacklist.csv", index=False)

        log("Market list created with {} stocks".format(len(self.market)))

    def get_portfolio_value(self):
        """Cash available to invest."""
        equity = self.kite.margins()["equity"]
        return equity.get("available", {}).get("live_balance", equity["net"])

    def liquid_tokens(self, stocks):
        """The tokens among `stocks` that trade actively enough to buy now."""
        if self.is_backtest:
            return {s.token for s in stocks if self.kite.is_liquid(s.token)}
        time.sleep(QUOTE_PAUSE)
        quotes = self.kite.quote([s.token for s in stocks])
        liquid = set()
        for stock in stocks:
            q = quotes.get(stock.token) or quotes.get(str(stock.token))
            if not q:
                continue
            bid = q['depth']['buy'][0]['price']
            ask = q['depth']['sell'][0]['price']
            if bid <= 0 or ask <= 0 or (ask - bid)/ask > MAX_SPREAD:
                continue
            if q['volume'] * q['average_price'] >= MIN_TURNOVER:
                liquid.add(stock.token)
        return liquid

    def pick_stocks(self, score):
        """The n_portfolio liquid stocks with the smallest positive score."""
        ranked = sorted((s for s in self.market if score(s) > 0), key=score)
        picked = []
        for start in range(0, len(ranked), QUOTE_CHUNK):
            chunk = ranked[start:start + QUOTE_CHUNK]
            liquid = self.liquid_tokens(chunk)
            picked += [s for s in chunk if s.token in liquid]
            if len(picked) >= self.n_portfolio:
                break
        return picked[:self.n_portfolio]

    def rebalance(self, score):
        """Sell everything, then buy the picked stocks weighted by 1/score.

        With no positive score there is no signal, so the money stays in cash.
        """
        picked = self.pick_stocks(score)

        # keep anything that could not be sold, so that the sale is tried again
        self.active_investments = [s for s in self.active_investments if not s.undevote()]
        picked = [s for s in picked if s not in self.active_investments]
        if not picked:
            return

        self.total_invest = self.get_portfolio_value() - BUFFER
        if self.total_invest <= 0:
            return
        amounts = capped_weights([1/score(s) for s in picked], MAX_WEIGHT) * self.total_invest
        prices = self.get_prices(s.token for s in picked)

        leftover = 0
        for stock, amount in zip(picked, amounts):
            # pass on what could not be spent, without breaking the cap
            amount = min(amount + leftover, MAX_WEIGHT * self.total_invest)
            price = prices.get(stock.token)
            unit_cost = price * (1 + COST_BUFFER) if price else np.inf
            leftover = amount - int(amount/unit_cost)*unit_cost if price else amount
            if amount < unit_cost:
                log("Not enough funds to devote in {0}".format(stock.trading_symbol))
            elif stock.devote(amount):
                self.active_investments.append(stock)

    def day_init_invest(self):
        # Does nothing until cum_index or nd_index is implemented: both are always 0 now
        self.rebalance(lambda s: s.cum_index + s.nd_index)

    def instant_invest(self, use_alt_index=False):
        if use_alt_index:
            self.rebalance(lambda s: s.alt_instant_index + beta*s.alt_index + alpha*s.nd_index)
        else:
            self.rebalance(lambda s: s.cum_instant_index + beta*s.cum_index + alpha*s.nd_index)

    def update_indexes(self):
        prices = self.get_prices(s.token for s in self.market)
        for stock in self.market:
            if stock.token in prices:
                stock.update_instant_index(prices[stock.token])

    def check_stop_losses(self):
        if not self.active_investments:
            return
        prices = self.get_prices(s.token for s in self.active_investments)
        for stock in self.active_investments:
            if stock.token in prices:
                stock.devo_undevo(prices[stock.token])

    def close_all(self):
        """Try to sell every holding. Returns True if nothing is left."""
        remaining = []
        for stock in self.active_investments:
            try:
                if not stock.undevote():
                    remaining.append(stock)
            except UnknownOrderState as e:
                print("CHECK KITE, order state unknown: {0}".format(e))
                # not retried: a second sale could open a short position
        self.active_investments = remaining
        return not remaining

    def is_daytime(self, time=None):
        """True on weekdays from 9:15 to 15:10. Does not know about market holidays."""
        now = pd.Timestamp.now(tz='Asia/Kolkata') if time is None else time
        minutes = now.hour*60 + now.minute + now.second/60
        return now.weekday() < 5 and 9*60 + 15 <= minutes <= 15*60 + 10

    def day_cycle(self):
        #CONSIDER ADDING A PRE-OPEN SEGMENT
        if not self.is_daytime():
            raise RuntimeError("Market is closed")
        try:
            self.day_init_invest()
            next_rebalance = time.monotonic()
            while self.is_daytime():
                try:
                    if time.monotonic() >= next_rebalance:
                        next_rebalance = time.monotonic() + self.time_tick_minutes*60
                        self.update_indexes()
                        self.instant_invest()
                    else:
                        self.check_stop_losses()
                except UnknownOrderState:
                    raise
                except Exception as e:  # e.g. a failed price request: try again next second
                    print("Error in trading loop: {0}".format(e))
                time.sleep(1)
        except UnknownOrderState as e:
            print("STOPPING. CHECK KITE, order state unknown: {0}".format(e))
            raise
        finally:
            # also runs on an error or Ctrl-C, so positions are not left open
            for attempt in range(10):
                if self.close_all():
                    break
                time.sleep(3)
            for stock in self.active_investments:
                print("STILL OPEN, close by hand: {0} x {1}".format(stock.trading_symbol, stock.units_owned))
