import pandas as pd
import argparse

def get_best_metrics(model_name):
    file_path = f"{model_name}/{model_name}/{model_name}_metrics.csv"
    df = pd.read_csv(file_path)
    
    # Get best training and validation accuracy
    best_train_acc = df['train_acc'].max()
    best_val_acc = df['val_acc'].max()
    
    # Get the epoch where the best accuracy occurred
    best_train_acc_epoch = df['train_acc'].idxmax() + 1  # Epoch is 1-based
    best_val_acc_epoch = df['val_acc'].idxmax() + 1  # Epoch is 1-based

    # Get best training and validation loss
    best_train_loss = df['train_loss'].min()  # We want to minimize loss
    best_val_loss = df['val_loss'].min()  # We want to minimize loss
    
    # Get the epoch where the best loss occurred
    best_train_loss_epoch = df['train_loss'].idxmin() + 1  # Epoch is 1-based
    best_val_loss_epoch = df['val_loss'].idxmin() + 1  # Epoch is 1-based
    
    # Print the best metrics and their corresponding epochs
    print(f"Best Training Accuracy: {best_train_acc}% at Epoch {best_train_acc_epoch}")
    print(f"Best Validation Accuracy: {best_val_acc}% at Epoch {best_val_acc_epoch}")
    print(f"Best Training Loss: {best_train_loss} at Epoch {best_train_loss_epoch}")
    print(f"Best Validation Loss: {best_val_loss} at Epoch {best_val_loss_epoch}")
    
    # Return the values for potential further use
    return (best_train_acc, best_val_acc, best_train_acc_epoch, best_val_acc_epoch,
            best_train_loss, best_val_loss, best_train_loss_epoch, best_val_loss_epoch)

def parse_args():
    parser = argparse.ArgumentParser(description="Extract the best accuracy and loss from a model's training log.")
    parser.add_argument('model_name', type=str, help='Model name (folder structure assumed)')
    return parser.parse_args()

if __name__ == "__main__":
    models = ["dual-bb", "mel-chroma", "mel-only", "mel-opt", "res-mel"]
    
    for model in models: 
        print(f"\n Performances of {model} \n\n")
        get_best_metrics(model)
