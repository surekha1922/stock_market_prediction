import numpy as np

def predict_future_30_days(model, data, scaler, time_step=60):

    future_predictions = []

    last_sequence = data[-time_step:]
    last_sequence = last_sequence.reshape(1, time_step, 1)

    for _ in range(30):

        next_price = model.predict(last_sequence, verbose=0)

        future_predictions.append(next_price[0][0])

        next_price = next_price.reshape(1,1,1)

        last_sequence = np.concatenate(
            (last_sequence[:,1:,:], next_price),
            axis=1
        )

    future_predictions = scaler.inverse_transform(
        np.array(future_predictions).reshape(-1,1)
    )

    return future_predictions