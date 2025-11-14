import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

try:
    # --- FIXED: Use the correct file names ---
    stock_data = pd.read_csv("stock_price.csv")
    sentiment_data = pd.read_csv("sentiment.csv")

    # --- Data Preparation ---
    
    # 1. Stock Data: Convert Date and set as index
    # --- FIXED: Use .dt.date and add utc=True to silence the warning ---
    stock_data['Date'] = pd.to_datetime(stock_data['Date'], utc=True).dt.date
    stock_data = stock_data.set_index('Date')
    stock_data = stock_data[['Close']] # Select only Close price
    
    # 2. Sentiment Data: Convert Date and set as index
    # --- FIXED: Use .dt.date ---
    sentiment_data['Date'] = pd.to_datetime(sentiment_data['Date']).dt.date
    sentiment_data = sentiment_data.set_index('Date')
    
    # Check if 'FinBERT score' column exists
    if 'FinBERT score' not in sentiment_data.columns:
        print("Error: 'FinBERT score' column not found in 'sentiment (1).csv'.")
        print("Available columns are:", sentiment_data.columns)
    else:
        sentiment_data = sentiment_data[['FinBERT score']] # Select only score
        
        # 3. Merge Data on Date Index
        merged_df = stock_data.join(sentiment_data, how='inner')
        
        # 4. Smooth the sentiment data with a rolling average to reduce noise
        merged_df['Sentiment_SMA_30'] = merged_df['FinBERT score'].rolling(window=30).mean()
        merged_df = merged_df.dropna()
        
        # --- Plotting ---
        fig, ax1 = plt.subplots(figsize=(14, 7))
        
        # Plot Stock Price on ax1 (left Y-axis)
        color = 'tab:blue'
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Stock Close Price (USD)', color=color, fontsize=12)
        ax1.plot(merged_df.index, merged_df['Close'], color=color, label='Close Price')
        ax1.tick_params(axis='y', labelcolor=color)

        # Create a second Y-axis (ax2) sharing the same X-axis
        ax2 = ax1.twinx()  
        color = 'tab:red'
        ax2.set_ylabel('30-Day Avg. Sentiment Score', color=color, fontsize=12)
        ax2.plot(merged_df.index, merged_df['Sentiment_SMA_30'], color=color, label='Sentiment (30-Day SMA)', linestyle='--')
        ax2.tick_params(axis='y', labelcolor=color)
        
        # Add a horizontal line at 0 for sentiment
        ax2.axhline(0, color='grey', linestyle=':', lw=1)

        # Add title and legend
        plt.title('Stock Price vs. 30-Day Avg. Sentiment Over Time', fontsize=16)
        fig.tight_layout()
        
        # Add a unified legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

        # Save the plot
        plt.savefig('stock_vs_sentiment_over_time.png')
        print("Stock vs. Sentiment over time plot saved as 'stock_vs_sentiment_over_time.png'")

except FileNotFoundError as e:
    print(f"Error: File not found. Make sure 'stock_price (1).csv' and 'sentiment (1).csv' are in the correct folder.")
    print(e)
except Exception as e:
    print(f"An error occurred: {e}")