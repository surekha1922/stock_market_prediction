import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from src.data_loader import load_stock_data
from src.predict import predict_future_30_days
from utils.metrics import calculate_rmse

st.title("📈 AI Stock Market Predictor")

symbol = st.text_input("Enter Stock Symbol", "AAPL")

if st.button("Predict"):

    df, scaled_data, scaler = load_stock_data(symbol)

    model = load_model("models/stock_model.h5")

    time_step = 60

    X_test = []
    y_test = []

    for i in range(time_step, len(scaled_data)):
        X_test.append(scaled_data[i-time_step:i])
        y_test.append(scaled_data[i])

    X_test = np.array(X_test)
    y_test = np.array(y_test)

    predicted = model.predict(X_test)

    predicted = scaler.inverse_transform(predicted)
    y_test = scaler.inverse_transform(y_test)

    rmse = calculate_rmse(y_test, predicted)

    st.subheader(f"Model RMSE: {rmse:.2f}")

    future_predictions = predict_future_30_days(
        model,
        scaled_data,
        scaler
    )

    fig = plt.figure(figsize=(10,5))

    plt.plot(y_test, label="Actual Price")
    plt.plot(predicted, label="Predicted Price")

    future_x = np.arange(len(y_test), len(y_test)+30)

    plt.plot(
        future_x,
        future_predictions,
        label="Future 30 Days"
    )

    plt.legend()

    st.pyplot(fig)

    st.subheader("Next 30 Days Prediction")

    for i,val in enumerate(future_predictions):
        st.write(f"Day {i+1}: {val[0]:.2f}")