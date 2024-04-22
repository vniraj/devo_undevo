import pandas as pd
import numpy as np

class kiteHistory:
    def __init__(self, initial_timestamp, n_days, token_list, initial_balance = 10000):
        self.current_timestamp = initial_timestamp
        self.n_days = n_days
        self.token_list = token_list
        self.initial_balance = initial_balance

    def get_data(self):
        
