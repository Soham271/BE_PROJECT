import numpy as np 
import pandas as pd 
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_absolute_percentage_error
import tensorflow as tf
import json

# hyperparameters
split = (0.85)
sequence_length = 10
epochs = 100
learning_rate = 0.02
seed = 1234

# loading stock price data
# ***CHANGED: Using 'stock_price (1).csv'***
stock_data = pd.read_csv("stock_price.csv")
column = ['Close']

len_stock_data = stock_data.shape[0]

# splitting data to train and test
train_examples = int(len_stock_data * split)
train_raw = stock_data[column].values[:train_examples]
test_raw = stock_data[column].values[train_examples:]

# normalizing data
scaler = MinMaxScaler()
# ***CHANGED: Fit on train_raw, transform both***
scaler.fit(train_raw)
train = scaler.transform(train_raw)
test = scaler.transform(test_raw)

# splitting training data to x and y
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    X = np.array(X).astype(np.float32)
    y = np.array(y).astype(np.float32)
    return X, y

X_train, y_train = create_sequences(train, sequence_length)
X_test, y_test_scaled = create_sequences(test, sequence_length) # This is y_test_scaled

# inverting normalization for y_test (actuals)
# ***CHANGED: Get y_test_inv (actuals) correctly***
y_test_actuals = scaler.inverse_transform(y_test_scaled)


#creating LSTM model
def model_create(X_train_data):
    tf.random.set_seed(seed)
    model = tf.keras.models.Sequential(
        [
            # ***CHANGED: Corrected input shape***
            tf.keras.Input(shape = (X_train_data.shape[1], X_train_data.shape[2])),
            tf.keras.layers.LSTM(units = 50, activation = "tanh", return_sequences = True),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.LSTM(units = 30, activation = "tanh", return_sequences = True),
            tf.keras.layers.Dropout(0.05),
            tf.keras.layers.LSTM(units = 20, activation = "tanh", return_sequences = False),
            tf.keras.layers.Dropout(0.01),
            tf.keras.layers.Dense(units = 1, activation = "linear")
        ]
    )

    model.compile(
        # ***CHANGED: Use 'mse' string or a loss instance***
        loss = "mse", 
        optimizer = tf.keras.optimizers.Adam(learning_rate = learning_rate)
    )

    # ***CHANGED: Capture history***
    history = model.fit(
        X_train_data, y_train,
        epochs = epochs,
        verbose = 1
    )
    return model, history.history # ***CHANGED: Return model and history***

# prediction on test set
def predict(model, X_test_data):
    predictions_scaled = model.predict(X_test_data)
    # ***CHANGED: Inverse transform predictions***
    predictions_inv = scaler.inverse_transform(predictions_scaled)
    return predictions_inv

# evaluation
def evaluate(predictions_inv, y_test_inv):
    mae = mean_absolute_error(y_test_inv, predictions_inv)
    mape = mean_absolute_percentage_error(y_test_inv, predictions_inv)
    return mae, mape, (1 - mape)

# trial runs
def run_model(n):
    total_mae = total_mape = total_acc = 0
    last_preds = None
    last_history = None
    
    for i in range(n):
        # ***CHANGED: Capture model and history***
        model, history = model_create(X_train) 
        predictions_inv = predict(model, X_test)
        
        # ***CHANGED: Evaluate against correct y_test_actuals***
        mae, mape, acc = evaluate(predictions_inv, y_test_actuals)
        
        total_mae += mae
        total_mape += mape 
        total_acc += acc 
        last_preds = predictions_inv
        last_history = history
        
    return (total_mae / n), (total_mape / n), (total_acc / n), last_preds, last_history

# run once
mae, mape, acc, preds, history_data = run_model(1)

print(f"Mean Absolute Error = {mae}")
# ***CHANGED: Print MAPE as percentage***
print(f"Mean Absolute Percentage Error = {mape * 100:.2f}%")
print(f"Accuracy = {acc}")

# ***NEW: Save data for plotting***
print("Saving data for plots...")

# Save history
with open('lstm_history.json', 'w') as f:
    json.dump(history_data, f)

# Save predictions and actuals
np.save('lstm_predictions.npy', preds)
np.save('lstm_actuals.npy', y_test_actuals)

print("Data saved successfully.")