import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("darkgrid")

try:
    # Load all actuals and predictions
    # Note: 'mlp_actuals.npy', 'lstm_actuals.npy', etc. should all be identical.
    # We only need to load one. 'mlp_actuals.npy' will be the reference.
    actuals = np.load('mlp_actuals.npy')
    
    mlp_preds = np.load('mlp_predictions.npy')
    lstm_preds = np.load('lstm_predictions.npy')
    lstm_bert_preds = np.load('lstm_bert_predictions.npy')
    
    # Ensure all arrays are the same length as 'actuals'
    # This handles any slight variations if create_sequences resulted in different lengths
    # (though they shouldn't if seq_length is the same)
    
    min_len = len(actuals)
    
    # Create a DataFrame for easy plotting
    plot_df = pd.DataFrame({
        'Day': np.arange(min_len),
        'Actual': actuals[:min_len].flatten(),
        'MLP': mlp_preds[:min_len].flatten(),
        'LSTM': lstm_preds[:min_len].flatten(),
        'LSTM-BERT': lstm_bert_preds[:min_len].flatten()
    })

    # Plot the results
    plt.figure(figsize=(15, 8))
    plt.plot(plot_df['Day'], plot_df['Actual'], label='Actual Price', color='blue', linewidth=2.5)
    plt.plot(plot_df['Day'], plot_df['MLP'], label='MLP Prediction', color='orange', linestyle='--', alpha=0.8)
    plt.plot(plot_df['Day'], plot_df['LSTM'], label='LSTM Prediction', color='green', linestyle='--', alpha=0.8)
    plt.plot(plot_df['Day'], plot_df['LSTM-BERT'], label='LSTM-BERT Prediction', color='purple', linestyle='--', alpha=0.8)
    
    plt.title('All Models: Prediction Comparison vs. Actual Price', fontsize=18)
    plt.xlabel('Time (Test Data Points)', fontsize=14)
    plt.ylabel('Stock Price', fontsize=14)
    plt.legend(fontsize=12)
    plt.tight_layout()

    # Save the plot
    plt.savefig('all_predictions_comparison_plot.png')
    print("All predictions comparison plot saved as 'all_predictions_comparison_plot.png'")

except FileNotFoundError:
    print("Error: One or more .npy files not found.")
    print("Please run 'run_mlp_and_save_data.py', 'run_lstm_and_save_data.py',")
    print("and 'run_lstm_bert_and_save_data.py' first to generate all data.")
except Exception as e:
    print(f"An error occurred: {e}")