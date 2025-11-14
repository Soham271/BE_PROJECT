import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import tensorflow as tf
import json

# hyperparameters
split = 0.85
sequence_length = 10
epochs = 100
learning_rate = 0.01
seed = 1234

# reproducibility
np.random.seed(seed)
tf.random.set_seed(seed)

# loading stock price data
# ***CHANGED: Using 'stock_price (1).csv'***
stock_data = pd.read_csv("stock_price.csv")
column = ['Close']

len_stock_data = stock_data.shape[0]

# splitting data to train and test (keep original values)
train_examples = int(len_stock_data * split)
train_raw = stock_data[column].values[:train_examples]  # shape (n_train, 1)
test_raw = stock_data[column].values[train_examples:]   # shape (n_test, 1)

# normalize: FIT scaler on train only, then transform both
scaler = MinMaxScaler()
scaler.fit(train_raw)                # fit only on train
train = scaler.transform(train_raw)      # scaled train
test = scaler.transform(test_raw)        # scaled test

# helper to create sequences and next-value targets
def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])    # shape (seq_length, n_features)
        y.append(data[i + seq_length])        # next time-step (1, )
    X = np.array(X).astype(np.float32)        # (n_samples, seq_length, n_features)
    y = np.array(y).astype(np.float32)        # (n_samples, 1)
    return X, y

X_train, y_train = create_sequences(train, sequence_length)
X_test, y_test = create_sequences(test, sequence_length)

print("X_train.shape:", X_train.shape)
print("y_train.shape:", y_train.shape)
print("X_test.shape:", X_test.shape)
print("y_test.shape:", y_test.shape)

# create MLP model that accepts (sequence_length, n_features) then flattens
def model_create():
    tf.random.set_seed(seed)
    n_features = X_train.shape[2]  # usually 1 for single 'Close' column
    inputs = tf.keras.Input(shape=(sequence_length, n_features))
    x = tf.keras.layers.Flatten()(inputs)
    x = tf.keras.layers.Dense(50, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Dense(30, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.05)(x)
    x = tf.keras.layers.Dense(20, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.01)(x)
    outputs = tf.keras.layers.Dense(1, activation="linear")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        loss="mse",
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
    )
    return model

# training + predict + evaluate helpers
def predict(model, X):
    preds = model.predict(X)
    # inverse transform predictions back to original scale
    preds_inv = scaler.inverse_transform(preds)
    return preds_inv

def evaluate(preds_inv, y_true_scaled):
    # inverse transform y_true
    y_true_inv = scaler.inverse_transform(y_true_scaled)
    mae = mean_absolute_error(y_true_inv, preds_inv)
    mape = mean_absolute_percentage_error(y_true_inv, preds_inv)  # returns fraction
    return mae, mape, (1 - mape), y_true_inv # ***CHANGED: Return y_true_inv***

# trial runs (n independent trainings)
def run_model(n=1):
    total_mae = total_mape = total_acc = 0.0
    last_preds = None
    last_history = None
    last_y_true_inv = None
    
    for i in range(n):
        model = model_create()
        es = tf.keras.callbacks.EarlyStopping(monitor="loss", patience=10, restore_best_weights=True)
        
        # ***CHANGED: Capture history object***
        history = model.fit(X_train, y_train, epochs=epochs, batch_size=32, verbose=1, callbacks=[es])
        
        preds_inv = predict(model, X_test)
        
        # ***CHANGED: Capture y_true_inv***
        mae, mape, acc, y_true_inv = evaluate(preds_inv, y_test)
        
        total_mae += mae
        total_mape += mape
        total_acc += acc
        last_preds = preds_inv
        last_history = history.history # ***CHANGED: Store history data***
        last_y_true_inv = y_true_inv # ***CHANGED: Store actuals***
        
    return (total_mae / n), (total_mape / n), (total_acc / n), last_preds, last_history, last_y_true_inv

# run once
mae, mape, acc, preds, history_data, actuals = run_model(1)

print(f"Mean Absolute Error = {mae:.4f}")
print(f"Mean Absolute Percentage Error = {mape * 100:.2f}%")
print(f"Pseudo-Accuracy (1 - MAPE) = {acc:.4f}")

# ***NEW: Save data for plotting***
print("Saving data for plots...")

# Save history
with open('mlp_history.json', 'w') as f:
    json.dump(history_data, f)

# Save predictions and actuals
np.save('mlp_predictions.npy', preds)
np.save('mlp_actuals.npy', actuals)

print("Data saved successfully.")