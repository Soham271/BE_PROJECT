import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

try:
    # Load the saved predictions and actuals
    preds = np.load('lstm_bert_predictions.npy')
    actuals = np.load('lstm_bert_actuals.npy')

    # Create a DataFrame for easy plotting
    plot_df = pd.DataFrame({
        'Day': np.arange(len(actuals)),
        'Actual Close Price': actuals.flatten(),
        'Predicted Close Price': preds.flatten()
    })

    # Plot the results
    plt.figure(figsize=(14, 7))
    plt.plot(plot_df['Day'], plot_df['Actual Close Price'], label='Actual Close Price', color='blue', marker='.', markersize=4)
    plt.plot(plot_df['Day'], plot_df['Predicted Close Price'], label='Predicted Close Price (LSTM-BERT)', color='purple', linestyle='--')
    
    plt.title('LSTM-BERT Model: Actual vs. Predicted Stock Prices', fontsize=16)
    plt.xlabel('Time (Test Data Points)', fontsize=12)
    plt.ylabel('Stock Price', fontsize=12)
    plt.legend(fontsize=10)
    plt.tight_layout()

    # Save the plot
    plt.savefig('lstm_bert_predictions_plot.png')
    print("LSTM-BERT predictions plot saved as 'lstm_bert_predictions_plot.png'")

except FileNotFoundError:
    print("Error: 'lstm_bert_predictions.npy' or 'lstm_bert_actuals.npy' not found.")
    print("Please run 'run_lstm_bert_and_save_data.py' first to generate the data.")
except Exception as e:
    print(f"An error occurred: {e}")