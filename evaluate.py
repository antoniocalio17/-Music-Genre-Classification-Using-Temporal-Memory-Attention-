import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

# Import model components and dataset
from src.models.models import ClassificationTMANet, DualBBClassificationTMANet, OptClassificationTMANet, ResNetClassificationTMANet
from dataset import GTZANDataset, collate_fn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("evaluation.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Configuration
SEED = 42
SAMPLE_RATE = 22050
NUM_CLASSES = 10
CLASSES = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    logger.info(f"Random seed set to {seed}")

def evaluate(model, device, test_loader, criterion):
    """Evaluate the model on the test set."""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    # Track per-class metrics
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    all_predictions = []
    all_labels = []
    all_probs = []  # Track probability distributions

    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Evaluation')
        for i, (memories, queries, labels) in enumerate(pbar):
            try:
                memories = memories.to(device)
                queries = queries.to(device)
                labels = labels.to(device)

                outputs = model(memories, queries)
                loss = criterion(outputs, labels)

                test_loss += loss.item()
                probs = torch.nn.functional.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Track predictions, probabilities, and labels
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
                # Update per-class metrics
                for c in range(NUM_CLASSES):
                    class_mask = (labels == c)
                    class_total[c] += class_mask.sum().item()
                    class_correct[c] += (predicted.eq(labels) & class_mask).sum().item()

                pbar.set_postfix({
                    'loss': test_loss/(i+1),
                    'acc': 100.*correct/total
                })
            except Exception as e:
                logger.error(f"Error in evaluation batch {i}: {str(e)}")
                continue

    # Calculate overall metrics
    avg_loss = test_loss / len(test_loader)
    accuracy = correct / total if total > 0 else 0
    
    # Calculate per-class accuracies
    class_accuracies = [class_correct[i]/class_total[i] if class_total[i] > 0 else 0 for i in range(NUM_CLASSES)]
    
    return avg_loss, accuracy, class_accuracies, all_predictions, all_labels, all_probs

def plot_confusion_matrix(predictions, labels, classes, save_path):
    """Generate and save confusion matrix."""
    cm = confusion_matrix(labels, predictions)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Normalized Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Confusion matrix saved to {save_path}")

def plot_class_accuracies(class_accuracies, classes, save_path):
    """Generate and save per-class accuracy bar plot."""
    plt.figure(figsize=(12, 6))
    sns.barplot(x=classes, y=[acc * 100 for acc in class_accuracies])
    plt.xlabel('Genre')
    plt.ylabel('Accuracy (%)')
    plt.title('Per-Class Accuracy')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Class accuracies plot saved to {save_path}")

def create_detailed_report(predictions, labels, probs, classes, save_dir):
    """Generate detailed classification report."""
    # Classification report from sklearn
    report = classification_report(labels, predictions, target_names=classes, output_dict=True)
    df_report = pd.DataFrame(report).transpose()
    report_path = os.path.join(save_dir, 'classification_report.csv')
    df_report.to_csv(report_path)
    
    # Confusion matrix (raw counts)
    cm = confusion_matrix(labels, predictions)
    df_cm = pd.DataFrame(cm, index=classes, columns=classes)
    cm_path = os.path.join(save_dir, 'confusion_matrix.csv')
    df_cm.to_csv(cm_path)
    
    # Sample analysis - check for most confident misclassifications
    predictions_array = np.array(predictions)
    labels_array = np.array(labels)
    probs_array = np.array(probs)
    
    # Find misclassified samples
    misclassified = predictions_array != labels_array
    
    # Get indices of misclassified samples
    misclassified_indices = np.where(misclassified)[0]
    
    # Get confidence scores for misclassified samples
    misclassified_probs = probs_array[misclassified]
    misclassified_preds = predictions_array[misclassified]
    misclassified_true = labels_array[misclassified]
    
    # Get confidence of predicted class for each misclassification
    misclassified_confidences = [probs_array[i, predictions_array[i]] for i in misclassified_indices]
    
    # Create dataframe of top misclassifications by confidence
    if len(misclassified_indices) > 0:
        misclass_data = []
        for i, idx in enumerate(misclassified_indices):
            misclass_data.append({
                'true_class': classes[labels_array[idx]],
                'predicted_class': classes[predictions_array[idx]],
                'confidence': misclassified_confidences[i],
                'sample_index': idx
            })
        
        df_misclass = pd.DataFrame(misclass_data)
        df_misclass = df_misclass.sort_values('confidence', ascending=False)
        misclass_path = os.path.join(save_dir, 'top_misclassifications.csv')
        df_misclass.to_csv(misclass_path, index=False)
        
    logger.info(f"Detailed classification reports saved to {save_dir}")
    
    return report

def save_metrics_summary(metrics, save_path):
    """Save evaluation metrics summary to a text file."""
    with open(save_path, 'w') as f:
        f.write(f"Test Loss: {metrics['test_loss']:.4f}\n")
        f.write(f"Test Accuracy: {metrics['test_accuracy']*100:.2f}%\n\n")
        
        f.write("Per-Class Accuracy:\n")
        for i, class_name in enumerate(CLASSES):
            f.write(f"  {class_name}: {metrics['class_accuracies'][i]*100:.2f}%\n")
        
        f.write(f"\nF1-Score (macro): {metrics['f1_macro']:.4f}\n")
        f.write(f"F1-Score (weighted): {metrics['f1_weighted']:.4f}\n")
    
    logger.info(f"Metrics summary saved to {save_path}")

def main():
    parser = argparse.ArgumentParser(description='Music Genre Classification Evaluation')
    parser.add_argument('--data_dir', type=str, default="Data/genres_original", help='Path to GTZAN dataset directory')
    parser.add_argument('--model', type=str, default="res-mel", help='Version of the model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=16, help='Input batch size for evaluation')
    parser.add_argument('--num_memory', type=int, default=7, help='Number of memory frames')
    parser.add_argument('--segment_duration', type=int, default=3, help='Duration of each segment in seconds')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Directory to save evaluation results')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=SEED, help='Random seed')
    args = parser.parse_args()

    # Set random seed
    set_seed(args.seed)

    # Create output directory
    model_name = args.model
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    eval_dir = os.path.join(args.output_dir, f"{model_name}_{timestamp}")
    os.makedirs(eval_dir, exist_ok=True)
    logger.info(f"Evaluation results will be saved to {eval_dir}")
    
    # Save evaluation args
    with open(os.path.join(eval_dir, 'evaluation_args.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    try:
        # Create test dataset
        logger.info(f"Creating test dataset...")
        
        test_dataset = GTZANDataset(
            root_dir=args.data_dir,
            split='test',
            num_memory_frames=args.num_memory,
            segment_duration=args.segment_duration,
            sample_rate=SAMPLE_RATE,
            classes=CLASSES, 
            seed=SEED,
            concat_chroma=True if args.model != "res-mel" else False
        )

        # Create data loader
        logger.info("Creating test data loader...")
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=args.workers,
            persistent_workers=True if args.workers > 0 else False,
            pin_memory=True if device.type == 'cuda' else False,
            drop_last=False
        )

        # Initialize model
        logger.info(f"Initializing {args.model}")
        if args.model == "mel-only": 
            model = ClassificationTMANet(
                key_channels=256,
                value_channels=512,
                num_classes=NUM_CLASSES, 
                chroma=False
            ).to(device)

        elif args.model == "mel-chroma": 
            model = ClassificationTMANet(
                key_channels=256,
                value_channels=512,
                num_classes=NUM_CLASSES, 
                chroma=True
            ).to(device)

        elif args.model == "res-mel": 
            model = ResNetClassificationTMANet(
                key_channels=256,
                value_channels=512,
                num_classes=NUM_CLASSES, 
                chroma=False
            ).to(device)

        elif args.model == "mel-opt": 
            model = OptClassificationTMANet(
                key_channels=256,
                value_channels=512,
                num_classes=NUM_CLASSES, 
                chroma=False
            ).to(device)

        elif args.model == "dual-bb":
            model = DualBBClassificationTMANet(
                key_channels=256,
                value_channels=512,
                num_classes=NUM_CLASSES
            ).to(device)

        # Load checkpoint
        logger.info(f"Loading checkpoint from {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model'])
        logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

        # Set loss function
        criterion = nn.CrossEntropyLoss()

        # Evaluate model
        logger.info("Starting evaluation...")
        test_loss, test_accuracy, class_accuracies, predictions, labels, probs = evaluate(
            model, device, test_loader, criterion
        )

        # Create detailed classification report
        report = create_detailed_report(predictions, labels, probs, CLASSES, eval_dir)

        # Extract additional metrics from the report
        f1_macro = report['macro avg']['f1-score']
        f1_weighted = report['weighted avg']['f1-score']

        # Collect all metrics
        metrics = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'class_accuracies': class_accuracies,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted
        }

        # Generate visualizations
        plot_confusion_matrix(
            predictions, labels, CLASSES, 
            os.path.join(eval_dir, 'confusion_matrix.png')
        )
        
        plot_class_accuracies(
            class_accuracies, CLASSES, 
            os.path.join(eval_dir, 'class_accuracies.png')
        )

        # Save metrics summary
        save_metrics_summary(metrics, os.path.join(eval_dir, 'evaluation_summary.txt'))

        # Save raw predictions and labels for future analysis
        np.save(os.path.join(eval_dir, 'test_predictions.npy'), np.array(predictions))
        np.save(os.path.join(eval_dir, 'test_labels.npy'), np.array(labels))
        np.save(os.path.join(eval_dir, 'test_probabilities.npy'), np.array(probs))

        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test Accuracy: {test_accuracy*100:.2f}%")
        logger.info(f"F1-Score (macro): {f1_macro:.4f}")
        logger.info(f"F1-Score (weighted): {f1_weighted:.4f}")
        logger.info(f"Per-Class Accuracies:")
        for i, class_name in enumerate(CLASSES):
            logger.info(f"  {class_name}: {class_accuracies[i]*100:.2f}%")
        
        logger.info(f"All evaluation results saved to {eval_dir}")

    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}", exc_info=True)
        raise

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.critical(f"Unhandled exception: {str(e)}", exc_info=True)
        raise