import yfinance as yf
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def load_stock_data(symbol):

    df = yf.download(symbol, start="2015-01-01", end="2024-01-01")

    data = df[['Close']].values

    scaler = MinMaxScaler(feature_range=(0,1))
    scaled_data = scaler.fit_transform(data)

    return df, scaled_data, scaler