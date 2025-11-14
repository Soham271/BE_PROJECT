import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

try:
    # Load sentiment data
    sentiment_data = pd.read_csv("sentiment.csv")
    
    # Check if 'FinBERT score' column exists
    if 'FinBERT score' not in sentiment_data.columns:
        print("Error: 'FinBERT score' column not found in 'sentiment (1).csv'.")
    else:
        # Plot the distribution (Histogram + KDE)
        plt.figure(figsize=(10, 6))
        sns.histplot(sentiment_data['FinBERT score'], kde=True, bins=30, color='skyblue')
        
        # Add a vertical line for the mean
        plt.axvline(sentiment_data['FinBERT score'].mean(), color='red', linestyle='--', label=f"Mean: {sentiment_data['FinBERT score'].mean():.2f}")
        
        plt.title('Distribution of FinBERT Sentiment Scores', fontsize=16)
        plt.xlabel('FinBERT Score', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.legend()
        plt.tight_layout()
        
        # Save the plot
        plt.savefig('sentiment_distribution_plot.png')
        print("Sentiment distribution plot saved as 'sentiment_distribution_plot.png'")

except FileNotFoundError:
    print("Error: 'sentiment (1).csv' not found.")
except Exception as e:
    print(f"An error occurred: {e}")