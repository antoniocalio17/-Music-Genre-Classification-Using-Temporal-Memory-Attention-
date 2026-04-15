import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

def plot(model_name):
    file_path = f"{model_name}/{model_name}/{model_name}_metrics.csv"
    df = pd.read_csv(file_path)
    epochs = df['Unnamed: 0']  # Epochs

    # Create visualizations folder if it doesn't exist
    os.makedirs('visualizations', exist_ok=True)

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['train_loss'], label='Train Loss')
    plt.plot(epochs, df['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{model_name}: Training and Validation Loss Over Epochs')
    plt.legend()
    plt.grid(True)
    loss_plot_path = f'visualizations/{model_name}_loss.png'
    plt.savefig(loss_plot_path)
    plt.close()
    print(f"Saved loss plot to {loss_plot_path}")

    # Plot Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, df['train_acc'], label='Train Accuracy')
    plt.plot(epochs, df['val_acc'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title(f'{model_name}: Training and Validation Accuracy Over Epochs')
    plt.legend()
    plt.grid(True)
    acc_plot_path = f'visualizations/{model_name}_accuracy.png'
    plt.savefig(acc_plot_path)
    plt.close()
    print(f"Saved accuracy plot to {acc_plot_path}")

def parse_args():
    parser = argparse.ArgumentParser(description="Plot and save training and validation loss/accuracy.")
    parser.add_argument('model_name', type=str, help='Model name (folder structure assumed)')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    plot(args.model_name)
