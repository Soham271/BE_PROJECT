import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

try:
    # Load stock data
    stock_data = pd.read_csv("stock_price.csv")
    # Load sentiment data
    sentiment_data = pd.read_csv("sentiment.csv")
    
    # --- Data Preparation (Same as Plot 12) ---
    
    # 1. Stock Data
    stock_data['Date'] = pd.to_datetime(stock_data['Date'], utc=True).dt.date
    stock_data['Daily Return'] = stock_data['Close'].pct_change()
    stock_relevant = stock_data[['Date', 'Daily Return']]
    
    # 2. Sentiment Data
    sentiment_data['Date'] = pd.to_datetime(sentiment_data['Date']).dt.date
    sentiment_relevant = sentiment_data[['Date', 'FinBERT score']]
    
    # 3. Merge Data
    merged_df = pd.merge(stock_relevant, sentiment_relevant, on='Date', how='inner')
    merged_df = merged_df.dropna()

    # --- Plotting ---
    
    # Create a scatter plot, 'reg' adds a regression line
    plt.figure(figsize=(10, 6))
    sns.regplot(
        data=merged_df, 
        x='FinBERT score', 
        y='Daily Return', 
        scatter_kws={'alpha':0.3, 's':10}, 
        line_kws={'color':'red'}
    )
    
    plt.title('Sentiment Score vs. Daily Stock Return', fontsize=16)
    plt.xlabel('FinBERT Score', fontsize=12)
    plt.ylabel('Daily Return', fontsize=12)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('sentiment_vs_returns_scatter.png')
    print("Sentiment vs. Returns scatter plot saved as 'sentiment_vs_returns_scatter.png'")

except FileNotFoundError:
    print("Error: 'stock_price (1).csv' or 'sentiment (1).csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")