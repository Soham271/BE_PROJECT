import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

try:
    # Load stock data
    stock_data = pd.read_csv("stock_price.csv")
    
    # Convert 'Date' to datetime objects
    stock_data['Date'] = pd.to_datetime(stock_data['Date'])
    
    # Plot the volume
    plt.figure(figsize=(14, 5))
    plt.bar(stock_data['Date'], stock_data['Volume'], color='green', alpha=0.6)
    
    # Add a moving average for volume
    vol_ma = stock_data['Volume'].rolling(window=50).mean()
    plt.plot(stock_data['Date'], vol_ma, color='red', linestyle='--', label='50-Day Avg. Volume')
    
    plt.title('Trading Volume Over Time', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Volume', fontsize=12)
    plt.legend()
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('stock_volume_plot.png')
    print("Stock volume plot saved as 'stock_volume_plot.png'")

except FileNotFoundError:
    print("Error: 'stock_price (1).csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")