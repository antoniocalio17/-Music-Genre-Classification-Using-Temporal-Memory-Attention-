import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm
import sys
import json
import pandas as pd
from datetime import datetime

# Import model components
from src.models.models import ClassificationTMANet, DualBBClassificationTMANet, OptClassificationTMANet, ResNetClassificationTMANet
from dataset import GTZANDataset, collate_fn

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Configuration
SEED = 42
SAMPLE_RATE = 22050
NUM_CLASSES = 10
CLASSES = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

# Set random seed
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    logger.info(f"Random seed set to {seed}")

def train(model, device, train_loader, optimizer, criterion, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = 0
    
    # Track per-class metrics
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    all_predictions = []
    all_labels = []

    pbar = tqdm(train_loader, desc=f'Train Epoch {epoch}')
    
    for i, (memories, queries, labels) in enumerate(pbar):
        try:
            memories = memories.to(device)
            queries = queries.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(memories, queries)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            num_batches += 1
            
            # Track predictions and labels for confusion matrix
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update per-class metrics
            for c in range(NUM_CLASSES):
                class_mask = (labels == c)
                class_total[c] += class_mask.sum().item()
                class_correct[c] += (predicted.eq(labels) & class_mask).sum().item()

            pbar.set_postfix({
                'loss': running_loss/(i+1),
                'acc': 100.*correct/total
            })
        except Exception as e:
            logger.error(f"Error in training batch {i}: {str(e)}")
            continue

    # Avoid division by zero if no batches were processed
    if num_batches == 0:
        return 0.0, 0.0, [], [], []
    
    # Calculate per-class accuracies
    class_accuracies = [correct/total if total > 0 else 0.0 for correct, total in zip(class_correct, class_total)]
    
    return running_loss/num_batches, correct/total, class_accuracies, all_predictions, all_labels

def validate(model, device, val_loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    num_batches = 0
    
    # Track per-class metrics
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for i, (memories, queries, labels) in enumerate(pbar):
            try:
                memories = memories.to(device)
                queries = queries.to(device)
                labels = labels.to(device)

                outputs = model(memories, queries)
                loss = criterion(outputs, labels)

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                num_batches += 1
                
                # Track predictions and labels for confusion matrix
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Update per-class metrics
                for c in range(NUM_CLASSES):
                    class_mask = (labels == c)
                    class_total[c] += class_mask.sum().item()
                    class_correct[c] += (predicted.eq(labels) & class_mask).sum().item()

                pbar.set_postfix({
                    'loss': running_loss/(i+1),
                    'acc': 100.*correct/total
                })
            except Exception as e:
                logger.error(f"Error in validation batch {i}: {str(e)}")
                continue

    # Avoid division by zero if no batches were processed
    if num_batches == 0:
        return 0.0, 0.0, [], [], []
    
    # Calculate per-class accuracies
    class_accuracies = [correct/total if total > 0 else 0.0 for correct, total in zip(class_correct, class_total)]
    
    return running_loss/num_batches, correct/total, class_accuracies, all_predictions, all_labels

def save_metrics_to_csv(metrics_dict, save_dir, model_name):
    """Save metrics to CSV file for easy import into analysis tools."""
    # Create dataframe with epoch as index
    num_epochs = len(metrics_dict['train_loss'])
    df = pd.DataFrame(index=range(1, num_epochs + 1))
    
    # Add metrics
    df['train_loss'] = metrics_dict['train_loss']
    df['val_loss'] = metrics_dict['val_loss']
    df['train_acc'] = [acc * 100 for acc in metrics_dict['train_acc']]
    df['val_acc'] = [acc * 100 for acc in metrics_dict['val_acc']]
    
    # Add per-class accuracies
    for i, class_name in enumerate(CLASSES):
        df[f'train_{class_name}_acc'] = [epoch_accs[i] * 100 for epoch_accs in metrics_dict['train_class_acc']]
        df[f'val_{class_name}_acc'] = [epoch_accs[i] * 100 for epoch_accs in metrics_dict['val_class_acc']]
    
    # Add learning rates
    df['learning_rate'] = metrics_dict['learning_rates']
    
    # Save to CSV
    csv_path = os.path.join(save_dir, f'{model_name}_metrics.csv')
    df.to_csv(csv_path)
    logger.info(f"Metrics saved to {csv_path}")
    return csv_path

def save_confusion_matrix_data(predictions, labels, save_dir, prefix):
    """Save prediction and label data for later confusion matrix generation."""
    np.save(os.path.join(save_dir, f'{prefix}_predictions.npy'), np.array(predictions))
    np.save(os.path.join(save_dir, f'{prefix}_labels.npy'), np.array(labels))

def main():
    parser = argparse.ArgumentParser(description='Music Genre Classification Training')
    parser.add_argument('--data_dir', type=str, default="Data/genres_original", help='Path to GTZAN dataset directory')
    parser.add_argument('--model', type=str, default="res-mel", help='version of the model')
    parser.add_argument('--batch_size', type=int, default=16, help='Input batch size for training')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--num_memory', type=int, default=7, help='Number of memory frames')
    parser.add_argument('--segment_duration', type=int, default=3, help='Duration of each segment in seconds')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=SEED, help='Random seed')
    args = parser.parse_args()

    # Set random seed
    set_seed(args.seed)

    # Create checkpoint directory
    model_name = args.model
    model_checkpoint_dir = os.path.join(args.checkpoint_dir, f"{model_name}")
    os.makedirs(model_checkpoint_dir, exist_ok=True)
    logger.info(f"Checkpoints will be saved to {model_checkpoint_dir}")
    
    # Save training args
    with open(os.path.join(model_checkpoint_dir, 'training_args.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    try:
        # Create datasets
        logger.info(f"Creating datasets...")
        
        train_dataset = GTZANDataset(
            root_dir=args.data_dir,
            split='train',
            num_memory_frames=args.num_memory,
            segment_duration=args.segment_duration,
            sample_rate=SAMPLE_RATE,
            classes=CLASSES, 
            seed=SEED,
            concat_chroma=True if args.model != "res-mel" else False
        )

        val_dataset = GTZANDataset(
            root_dir=args.data_dir,
            split='val',
            num_memory_frames=args.num_memory,
            segment_duration=args.segment_duration,
            sample_rate=SAMPLE_RATE,
            classes=CLASSES,
            seed=SEED,
            concat_chroma=True if args.model != "res-mel" else False
        )

        # Create data loaders
        logger.info("Creating data loaders...")
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=args.workers,
            persistent_workers=True if args.workers > 0 else False,
            pin_memory=True if device.type == 'cuda' else False,
            drop_last=False
        )

        val_loader = DataLoader(
            val_dataset,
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

        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0001)  # 0.01 is the L2 penalty
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=3, factor=0.5)

        # Resume from checkpoint if specified
        start_epoch = 1
        best_val_acc = 0.0
        
        if args.resume:
            if os.path.isfile(args.resume):
                logger.info(f"Loading checkpoint from {args.resume}")
                checkpoint = torch.load(args.resume, map_location=device)
                start_epoch = checkpoint['epoch'] + 1
                best_val_acc = checkpoint['best_acc']
                model.load_state_dict(checkpoint['model'])
                optimizer.load_state_dict(checkpoint['optimizer'])
                scheduler.load_state_dict(checkpoint['scheduler'])
                logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
            else:
                logger.warning(f"No checkpoint found at {args.resume}")

        # Training loop
        logger.info("Starting training...")
        
        # Initialize metric tracking
        metrics = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'train_class_acc': [],
            'val_class_acc': [],
            'learning_rates': []
        }
        
        for epoch in range(start_epoch, args.epochs + 1):
            # Get current learning rate
            current_lr = optimizer.param_groups[0]['lr']
            metrics['learning_rates'].append(current_lr)
            
            # Train and validate
            train_loss, train_acc, train_class_accs, train_preds, train_labels = train(
                model, device, train_loader, optimizer, criterion, epoch
            )
            val_loss, val_acc, val_class_accs, val_preds, val_labels = validate(
                model, device, val_loader, criterion
            )
            
            # Update learning rate based on validation accuracy
            scheduler.step(val_acc)

            # Track metrics
            metrics['train_loss'].append(train_loss)
            metrics['train_acc'].append(train_acc)
            metrics['val_loss'].append(val_loss)
            metrics['val_acc'].append(val_acc)
            metrics['train_class_acc'].append(train_class_accs)
            metrics['val_class_acc'].append(val_class_accs)
            
            # Save the final epoch predictions for later analysis
            if epoch == args.epochs:
                save_confusion_matrix_data(train_preds, train_labels, model_checkpoint_dir, 'train')
                save_confusion_matrix_data(val_preds, val_labels, model_checkpoint_dir, 'val')

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_acc': best_val_acc,
                }, os.path.join(model_checkpoint_dir, 'best_model.pth'))
                logger.info(f"New best model saved with validation accuracy: {val_acc*100:.2f}%")

            # Save checkpoint
            if epoch % 5 == 0 or epoch == args.epochs:
                torch.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_acc': best_val_acc,
                }, os.path.join(model_checkpoint_dir, f'checkpoint_epoch_{epoch}.pth'))

            logger.info(f'Epoch {epoch}:')
            logger.info(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%')
            logger.info(f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%')
            logger.info('-' * 50)
            
            # Save metrics after each epoch
            with open(os.path.join(model_checkpoint_dir, 'metrics.json'), 'w') as f:
                json.dump(metrics, f, indent=4)
        
        # After training is complete, generate CSV for analysis
        csv_path = save_metrics_to_csv(metrics, model_checkpoint_dir, args.model)
        
        # Generate summary report
        with open(os.path.join(model_checkpoint_dir, 'training_summary.txt'), 'w') as f:
            f.write(f"Model: {args.model}\n")
            f.write(f"Training completed at: {datetime.now()}\n")
            f.write(f"Total epochs: {args.epochs}\n")
            f.write(f"Best validation accuracy: {best_val_acc*100:.2f}%\n")
            f.write(f"Final training accuracy: {train_acc*100:.2f}%\n")
            f.write(f"Final validation accuracy: {val_acc*100:.2f}%\n")
            f.write("\nPer-class validation accuracy:\n")
            for i, class_name in enumerate(CLASSES):
                f.write(f"  {class_name}: {val_class_accs[i]*100:.2f}%\n")
            
            f.write("\nTraining parameters:\n")
            for key, value in vars(args).items():
                f.write(f"  {key}: {value}\n")
        
        logger.info(f"Training summary saved to {model_checkpoint_dir}/training_summary.txt")
        logger.info(f"All training data saved to {model_checkpoint_dir}")

    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        raise

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.critical(f"Unhandled exception: {str(e)}", exc_info=True)
        raise