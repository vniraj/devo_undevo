import pandas as pd
import numpy as np
import datetime

class kiteHistory:
    def __init__(self, kite_object, initial_date, n_days, instrument_dump, initial_balance = 10000):
        self.current_date = initial_date
        self.current_timestamp = pd.Timestamp(year=initial_date.year, month=initial_date.month, day=initial_date.day, hour=9, minute=15)
        self.n_days = n_days
        self.instrument_dump = instrument_dump
        self.current_balance = initial_balance
        self.kite = kite_object
        self.historical_data = {}
        self.fetch_historical_data()
        self.setup_ownership_data()

        self.VARIETY_REGULAR = 'regular'
        self.EXCHANGE_NSE = 'NSE'
        self.EXCHANGE_MCX = 'MCX'
        self.EXCHANGE_CDS = 'CDS'
        self.TRANSACTION_TYPE_BUY = 'BUY'
        self.TRANSACTION_TYPE_SELL = 'SELL'
        self.ORDER_TYPE_MARKET = 'MARKET'
        self.PRODUCT_MIS = 'MIS'
        

    def instruments(self, exchange = 'NSE'):
        return self.instrument_dump[self.instrument_dump['exchange'] == exchange]
    
    def setup_ownership_data(self):
        self.units_owned ={}
        for token in self.instruments()['instrument_token']:
            self.units_owned[token] = 0

    def margins(self):
        stock_margin = 0
        for token in self.instruments()['instrument_token']:
            if self.units_owned[token] > 0:
                stock_margin += self.units_owned[token]*self.ltp(token)[token]['last_price']

        return {"equity" : {"cash": self.current_balance,"net": self.current_balance + stock_margin}}

    def fetch_historical_data(self):
        interval = 'minute'
        col_names = ['date', 'open', 'high", "low', 'close']
        for token in self.instruments()['instrument_token']:    
            self.historical_data[token]=pd.DataFrame(self.kite.historical_data(token, self.current_date,self.current_date + pd.Timedelta(value = self.n_days, unit = 'days'), interval), columns = col_names)
            self.historical_data[token].rename(columns = {'date': 'timestamp'}, inplace = True)
            self.historical_data[token].set_index(['timestamp'], inplace=True)

    def ltp(self, instrument):
        if self.current_timestamp in self.historical_data[instrument].index:
            ltp =  self.historical_data[instrument].loc[self.current_timestamp]['open']
        else:
            #find the last timestamp before the current timestamp
            #return the open price of that timestamp
            
            last_valid_time_stamp = np.searchsorted(self.historical_data[instrument].index, self.current_timestamp) - 1
            #interpolate between open and close
            open_price = self.historical_data[instrument].iloc[last_valid_time_stamp]['open']
            close_price = self.historical_data[instrument].iloc[last_valid_time_stamp]['close']
            time_diff = self.current_timestamp - last_valid_time_stamp
            ltp = open_price + (close_price - open_price)*time_diff.seconds/60

        return {instrument : {"last_price" : ltp}}

    def place_order(self, instrument, transaction_type, quantity, order_type, product, variety):
        if transaction_type == self.TRANSACTION_TYPE_BUY:
            ltp = self.ltp(instrument)[instrument]['last_price']
            if ltp*quantity > self.current_balance:
                print("Insufficient Balance")
                return
            self.units_owned[instrument] += quantity
            self.current_balance -= quantity*self.ltp(instrument)[instrument]['last_price']
        elif transaction_type == self.TRANSACTION_TYPE_SELL:
            if quantity > self.units_owned[instrument]:
                print("Insufficient Quantity")
                return
            self.units_owned[instrument] -= quantity
            self.current_balance += quantity*self.ltp(instrument)[instrument]['last_price']

        
