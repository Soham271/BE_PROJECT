import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

try:
    # Load stock data
    stock_data = pd.read_csv("stock_price.csv")
    
    # Convert 'Date' to datetime objects
    stock_data['Date'] = pd.to_datetime(stock_data['Date'])
    
    # Calculate Simple Moving Averages (SMAs)
    stock_data['SMA_50'] = stock_data['Close'].rolling(window=50).mean()
    stock_data['SMA_200'] = stock_data['Close'].rolling(window=200).mean()
    
    # Plot the time series
    plt.figure(figsize=(14, 7))
    plt.plot(stock_data['Date'], stock_data['Close'], label='Close Price', color='blue', alpha=0.7)
    plt.plot(stock_data['Date'], stock_data['SMA_50'], label='50-Day SMA', color='orange', linestyle='--')
    plt.plot(stock_data['Date'], stock_data['SMA_200'], label='200-Day SMA', color='red', linestyle='--')
    
    plt.title('Stock Close Price with 50 & 200-Day Moving Averages', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Stock Price (USD)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('stock_price_with_ma_plot.png')
    print("Stock price with moving averages plot saved as 'stock_price_with_ma_plot.png'")

except FileNotFoundError:
    print("Error: 'stock_price (1).csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")