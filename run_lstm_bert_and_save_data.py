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

# loading stock price and news data
# ***CHANGED: Using 'stock_price (1).csv' and 'sentiment (1).csv'***
stock_data = pd.read_csv("stock_price.csv")
news_data = pd.read_csv("sentiment.csv")
stock_column = ['Close']
news_column = ['FinBERT score']

# ***Ensure dataframes are aligned***
# This assumes 'stock_data' and 'news_data' have the same length and correspond row-by-row
# If they don't, a merge on 'Date' would be required.
# Assuming they are aligned based on original script.
if len(stock_data) != len(news_data):
    print("Warning: Stock and news data have different lengths. This might cause errors.")
    # Attempt to align - This is a simple fix, a proper merge on Date is better
    min_len = min(len(stock_data), len(news_data))
    stock_data = stock_data.iloc[:min_len]
    news_data = news_data.iloc[:min_len]

len_stock_data = stock_data.shape[0]

# splitting data to train and test
train_examples = int(len_stock_data * split)

# Stock data
train_stock_raw = stock_data[stock_column].values[:train_examples]
test_stock_raw = stock_data[stock_column].values[train_examples:]

# News data
train_sentiment = news_data[news_column].values[:train_examples]
test_sentiment = news_data[news_column].values[train_examples:]

# normalizing stock data
scaler = MinMaxScaler()
scaler.fit(train_stock_raw)
train_stock = scaler.transform(train_stock_raw)
test_stock = scaler.transform(test_stock_raw)

# Sentiment data (MinMax scaling is also good practice here)
scaler_sent = MinMaxScaler()
scaler_sent.fit(train_sentiment)
train_sentiment_scaled = scaler_sent.transform(train_sentiment)
test_sentiment_scaled = scaler_sent.transform(test_sentiment)


# helper to create sequences
def create_sequences(stock_data, sentiment_data, seq_length):
    X, y = [], []
    for i in range(len(stock_data) - seq_length):
        # Stock prices for sequence_length days
        stock_seq = stock_data[i : i + seq_length]
        
        # Sentiment scores for *those same days*
        # *** CHANGED: Using sentiment from i to i + seq_length ***
        sent_seq = sentiment_data[i : i + seq_length]
        
        # Concatenate features: (seq_length, 2)
        combined_seq = np.concatenate([stock_seq, sent_seq], axis=1)
        
        X.append(combined_seq)
        y.append(stock_data[i + seq_length])
        
    X = np.array(X).astype(np.float32)
    y = np.array(y).astype(np.float32)
    return X, y

# Create sequences
X_train, y_train = create_sequences(train_stock, train_sentiment_scaled, sequence_length)
X_test, y_test_scaled = create_sequences(test_stock, test_sentiment_scaled, sequence_length)

# Get actual (unscaled) y_test values for evaluation
y_test_actuals = scaler.inverse_transform(y_test_scaled)

print("X_train.shape:", X_train.shape)
print("y_train.shape:", y_train.shape)
print("X_test.shape:", X_test.shape)
print("y_test_scaled.shape:", y_test_scaled.shape)


#creating LSTM model
def model_create(X_train_data):
    tf.random.set_seed(seed)
    n_features = X_train_data.shape[2] # Should be 2 (Stock + Sentiment)
    
    model = tf.keras.models.Sequential(
        [
            # ***CHANGED: Corrected input shape***
            tf.keras.Input(shape = (X_train_data.shape[1], n_features)),
            tf.keras.layers.LSTM(units = 70, activation = "tanh", return_sequences = True),
            tf.keras.layers.LSTM(units = 30, activation = "tanh", return_sequences = True),
            tf.keras.layers.LSTM(units = 10, activation = "tanh", return_sequences = False),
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
        model, history = model_create(X_train) 
        predictions_inv = predict(model, X_test)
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
with open('lstm_bert_history.json', 'w') as f:
    json.dump(history_data, f)

# Save predictions and actuals
np.save('lstm_bert_predictions.npy', preds)
np.save('lstm_bert_actuals.npy', y_test_actuals)

print("Data saved successfully.")