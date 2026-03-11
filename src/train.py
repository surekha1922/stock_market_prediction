import numpy as np
from src.data_loader import load_stock_data
from src.model import build_model

def train_model(symbol="AAPL"):

    df, scaled_data, scaler = load_stock_data(symbol)

    time_step = 60

    X = []
    y = []

    for i in range(time_step, len(scaled_data)):
        X.append(scaled_data[i-time_step:i])
        y.append(scaled_data[i])

    X = np.array(X)
    y = np.array(y)

    model = build_model(time_step)

    model.fit(
        X,
        y,
        epochs=5,
        batch_size=32
    )

    model.save("models/stock_model.h5")

    return model, scaler, scaled_data