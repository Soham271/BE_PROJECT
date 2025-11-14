import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import seaborn as sns

sns.set_style("darkgrid")

try:
    # --- FIXED: Use the correct file name ---
    stock_data = pd.read_csv("stock_price.csv")
    
    # --- FIXED: Added utc=True ---
    stock_data['Date'] = pd.to_datetime(stock_data['Date'], utc=True)
    stock_data = stock_data.set_index('Date')
    
    # --- FIXED: Use .ffill() ---
    stock_data = stock_data.asfreq('D').ffill()
    
    # --- FIXED: Changed period from 365 to 364 ---
    # This is because the data has 729 rows, but period=365 requires 730 (2*365).
    # period=364 only requires 728 (2*364), which works.
    decomposition = seasonal_decompose(stock_data['Close'], model='additive', period=364)

    # Plot the components
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    
    decomposition.observed.plot(ax=ax1)
    ax1.set_ylabel('Observed')
    
    decomposition.trend.plot(ax=ax2)
    ax2.set_ylabel('Trend')
    
    decomposition.seasonal.plot(ax=ax3)
    ax3.set_ylabel('Seasonal')
    
    decomposition.resid.plot(ax=ax4)
    ax4.set_ylabel('Residual')
    
    plt.suptitle('Stock Price Time-Series Decomposition', fontsize=16, y=1.02)
    plt.xlabel('Date')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('stock_decomposition_plot.png')
    print("Stock decomposition plot saved as 'stock_decomposition_plot.png'")

except FileNotFoundError:
    # --- FIXED: Updated error message ---
    print("Error: 'stock_price (1).csv' not found.")
except ImportError:
    print("Error: 'statsmodels' library not found. This script requires it.")
except Exception as e:
    print(f"An error occurred: {e}")