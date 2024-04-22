import numpy as np
import time
from datetime import datetime
import pandas as pd


alpha = 0.4
beta = 0.1
gamma = 0.8
rho = 0.4
BUFFER = 10000



class Stock:
    def __init__(self, kiteobject, stock_token, trading_symbol, exchange):
        self.kite = kiteobject
        self.stock_id = stock_token
        self.trading_symbol = trading_symbol
        self.exchange = exchange

        self.amount_devoted = 0
        self.amount_devoted_leftover = 0
        self.devoted = False
        self.ready_to_sell = False
        self.ready_to_buy = False
        self.units_owned = 0

        self.cum_index = 0 #past history index
        self.instant_index = 0 #local history index
        self.cum_instant_index = 0 #cumulative local history index
        self.alt_index = 0
        self.nd_index = 0 #outside sources

    def get_stock_price(self):
        return self.kite.ltp(self.exchange + ":" + self.trading_symbol)[self.exchange + ":" + self.trading_symbol]['last_price']

    def buy(self, amount):
        current_price = self.get_stock_price()
        units_to_buy = int(amount/current_price)
        try:
            orderId = self.kite.place_order(
                variety=self.kite.VARIETY_REGULAR, 
                exchange=self.exchange, 
                tradingsymbol=self.trading_symbol, 
                transaction_type=self.kite.TRANSACTION_TYPE_BUY, 
                quantity=units_to_buy,  
                product=self.kite.PRODUCT_MIS, 
                order_type=self.kite.ORDER_TYPE_MARKET)
            self.units_owned += units_to_buy
            
            self.amount_devoted_leftover -= current_price*units_to_buy
            #logging. info('Order placed successfully, orderId = As', orderId)
            print("kite: place order {0} Qty: {1} Direction: {2} Sucessful orderid {3}" .format(self.trading_symbol, self.units_owned, "BUY", orderId))
            return orderId
    
        except Exception as e:
            #logging. infol('Order placement failed: %s', e)
            print("Kite Order Failed {0}".format(e))

    def sell(self, amount):
        current_price = self.get_stock_price()
        units_to_sell = int(amount/current_price)
        try:
            orderId = self.kite.place_order(
                variety=self.kite.VARIETY_REGULAR, 
                exchange=self.exchange, 
                tradingsymbol=self.trading_symbol, 
                transaction_type=self.kite.TRANSACTION_TYPE_SELL, 
                quantity=units_to_sell,  
                product=self.kite.PRODUCT_MIS, 
                order_type=self.kite.ORDER_TYPE_MARKET)
            self.units_owned -= units_to_sell
            self.amount_devoted_leftover += current_price*units_to_sell
            self.amount_devoted = self.amount_devoted_leftover + current_price*self.units_owned
            
            #logging. info('Order placed successfully, orderId = As', orderId)
            print("kite: place order {0} Qty: {1} Direction: {2} Sucessful orderid {3}" .format(self.trading_symbol, units_to_sell, "SELL", orderId))
            return orderId
    
        except Exception as e:
            #logging. infol('Order placement failed: %s', e)
            print("Kite Order Failed {0}".format(e))


    def sell_all(self):
        try:
            current_price = self.get_stock_price()
            orderId = self.kite.place_order(
                variety=self.kite.VARIETY_REGULAR, 
                exchange=self.exchange, 
                tradingsymbol=self.trading_symbol, 
                transaction_type=self.kite.TRANSACTION_TYPE_SELL, 
                quantity=self.units_owned,  
                product=self.kite.PRODUCT_MIS, 
                order_type=self.kite.ORDER_TYPE_MARKET)
            self.amount_devoted_leftover += current_price*self.units_owned
            self.amount_devoted = self.amount_devoted_leftover
            
            self.units_owned = 0
            #logging. info('Order placed successfully, orderId = As', orderId)
            print("kite: place order {0} Qty: {1} Direction: {2} Sucessful orderid {3}" .format(self.trading_symbol, "all_units", "SELL", orderId))
            return orderId
    
        except Exception as e:
            #logging. infol('Order placement failed: %s', e)
            print("Kite Order Failed {0}".format(e))
        

    def devote(self, amount):
        self.amount_devoted = amount
        self.devoted = True
        current_price = self.get_stock_price()
        self.deltabuy(amount)
        self.ready_to_sell = True
        self.max_amount = current_price
        self.min_amount = current_price
    
    def undevote(self):
        self.sell_all()
        amount_devoted = self.amount_devoted
        self.amount_devoted = 0
        self.devoted = False
        self.max_amount = -np.inf
        self.min_amount = +np.inf
        return amount_devoted

    def devo_undevo(self):
        if self.devoted:
            current_price = self.get_stock_price()
            self.amount_devoted = current_price * self.units_owned
            self.max_amount = max(self.max_amount, current_price)
            self.min_amount = min(self.min_amount, current_price)
            if current_price < 0.9*self.max_amount and self.ready_to_sell:
                self.sell_all()
                self.ready_to_sell = False
                self.min_amount = current_price
                self.ready_to_buy = True
            elif current_price > 1.1*self.min_amount and self.ready_to_buy:
                self.buy(self.amount_devoted)
                self.ready_to_sell = True
                self.max_amount = current_price
                self.ready_to_buy = False
        else:
            Exception("Stock not devoted")

    def delta_buy(self, amount):
        amount_invested = self.units_owned*self.get_stock_price()
        if amount_invested > amount:
            self.sell(amount_invested - amount)
        elif amount_invested < amount:
            self.buy(amount - amount_invested)
        self.amount_devoted = amount

    def calculate_nd_index(self):
        #ADD FUNCTION TO CALCULATE ND INDEX
        self.nd_index  = 0

    def update_cum_index(self):
        #ADD FUNCTION TO CALCULATE CUM INDEX (Something like a 10 day moving average)
        yesterday_end_price = 0
        yesterday_start_price = 0
        self.cum_index = self.cum_index*gamma + (yesterday_end_price - yesterday_start_price)/yesterday_start_price
        self.alt_index = -self.cum_index*rho + (yesterday_end_price - yesterday_start_price)/yesterday_start_price

    def update_instant_index(self):
        #ADD FUNCTION TO CALCULATE INSTANT INDEX (Something like a 10 minute moving average)
        period_end_price = 0
        period_start_price = 0

        self.alt_instant_index = -self.cum_instant_index*rho + (period_end_price - period_start_price)/period_start_price
        self.cum_instant_index = self.cum_instant_index*gamma + (period_end_price - period_start_price)/period_start_price


class Algorithm:
    def __init__(self, kite_object, n_portfolio, exchange_name = "NSE"):
        self.kite = kite_object

        self.exchange_name = exchange_name

        if exchange_name == "CDS":
            self.exchange = self.kite.EXCHANGE_CDS
        elif exchange_name == "MCX":
            self.exchange = self.kite.EXCHANGE_MCX
        elif exchange_name == "NSE":
            self.exchange = self.kite.EXCHANGE_NSE
        else:
            Exception("Invalid exchange name")

        self.market = []
        self.market_list() #list the stocks in market
        self.active_investments = []
        self.time_tick_minutes = 2 
        self.n_portfolio = n_portfolio

    def market_list(self):
        instrument_dump = self.kite.instruments(exchange=self.exchange_name)
        instrument_df = pd.DataFrame(instrument_dump)
        whitelist = pd.read_csv("whitelist.csv")
        whitelist_add = []
        blacklist = pd.read_csv("blacklist.csv")
        blacklist_add = []
        for index, row in instrument_df.iterrows():
            if row['instrument_token'] in blacklist['instrument_token'].values:
                continue

            if row['instrument_token'] in whitelist['instrument_token'].values:
                stock = Stock(self.kite, row['instrument_token'], row['tradingsymbol'], self.exchange)
                self.market.append(stock)
                continue

            if row['segment'] != self.exchange_name:
                blacklist_add.append(row['instrument_token'])
                continue
            
            stock = Stock(self.kite, row['instrument_token'], row['tradingsymbol'], self.exchange)
            try:
                if stock.get_stock_price() <= 1:
                    blacklist_add.append(row['instrument_token'])
                    continue
                    
            except:
                blacklist_add.append(row['instrument_token'])
                continue

            
            self.market.append(stock)
            whitelist_add.append(row['instrument_token'])
        whitelist = pd.concat([whitelist, pd.DataFrame(whitelist_add, columns = ['instrument_token'])])
        blacklist = pd.concat([blacklist, pd.DataFrame(blacklist_add, columns = ['instrument_token'])])
        whitelist.to_csv("whitelist.csv")
        blacklist.to_csv("blacklist.csv")

        print("Market list created with {} stocks".format(len(self.market)))
        
    def get_portfolio_value(self):
        return self.kite.margins()["equity"]["net"]

    def is_daytime():
        now = datetime.now()
        target_time = now.replace(hour=9, minute=15, second=0, microsecond=0)
        past_915 = now > target_time

        now = datetime.now()
        target_time = now.replace(hour=15, minute=15, second=0, microsecond=0)
        before_1530 = now < target_time

        return past_915 and before_1530

    def day_init_invest(self):
        # return the top n_portfolio stocks in self.market sorted by instant_index + nd_index
        sorted_market = sorted(self.market, key=lambda x: x.cum_index + x.nd_index, reverse=True)[:self.n_portfolio]
        success_indexes = np.array([stock.cum_index + stock.nd_index for stock in sorted_market])
        success_indexes = success_indexes / success_indexes.sum()
        self.total_invest = self.get_portfolio_value() - BUFFER
        invest_amounts = success_indexes * self.total_invest
        for i, stock in enumerate(sorted_market):
            stock.devote(invest_amounts[i])
        for stock in self.active_investments:
            if stock not in sorted_market:
                stock.undevote()
        self.active_investments = sorted_market

    def instant_invest(self):
        sorted_market = sorted(self.market, key=lambda x: x.instant_index + 0.1*x.cum_index +0.5*x.nd_index, reverse=True)[:self.n_portfolio]
        success_indexes = np.array([stock.instant_index + beta*stock.cum_index + alpha*stock.nd_index for stock in sorted_market])
        success_indexes = success_indexes / success_indexes.sum()
        self.total_invest = self.get_portfolio_value() - BUFFER
        invest_amounts = success_indexes * self.total_invest
        for stock in self.active_investments:
            if stock not in sorted_market:
                stock.undevote()
        for i, stock in enumerate(sorted_market):
            stock.devote(invest_amounts[i])
        self.active_investments = sorted_market

    def is_daytime(self):
        now = datetime.now()
        target_time = now.replace(hour=9, minute=15, second=0, microsecond=0)
        past_915 = now > target_time

        now = datetime.now()
        target_time = now.replace(hour=15, minute=10, second=0, microsecond=0)
        before_1510 = now < target_time

        return past_915 and before_1510

    def day_cycle(self):
        #CONSIDER ADDING A PRE-OPEN SEGMENT
        if not self.is_daytime():
            #throw error that market is closed
            Exception("Market is closed")
            return
        self.day_init_invest()
        #a loop that runs from 9:15 to 15:15 ticking once every second
        i = 0
        while self.is_daytime():
            if i % (self.time_tick_minutes*60) == 0:
                for stock in self.market:
                    stock.update()
                self.instant_invest()
                continue
            for stock in self.active_investments:
                stock.devo_undevo()
            time.sleep(1)
            i += 1
        for stock in self.active_investments:
            stock.undevote()
        

        
        

    

    



        
