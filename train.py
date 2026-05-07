import os
import argparse
import logging
import random
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm
import time

from config import *
from dataset import get_dataloaders, VOCSegmentationDataset
from model import get_model, get_criterion

def set_random_seeds(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_iou(preds, targets, num_classes):
    """Calculate mean IoU."""
    ious = []
    preds = preds.view(-1)
    targets = targets.view(-1)
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = targets == cls
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        if union == 0:
            ious.append(float('nan'))  # If no ground truth, do not include in IoU
        else:
            ious.append((intersection / union).item())
    return np.nanmean(ious)

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device, use_amp):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    for images, masks in tqdm(dataloader, desc="Training"):
        images, masks = images.to(device), masks.to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

def validate(model, dataloader, criterion, device, num_classes):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    ious = []
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Validating"):
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)
            running_loss += loss.item() * images.size(0)

            preds = torch.argmax(outputs, dim=1)
            iou = calculate_iou(preds, masks, num_classes)
            ious.append(iou)

    epoch_loss = running_loss / len(dataloader.dataset)
    mean_iou = np.mean(ious)
    return epoch_loss, mean_iou

def train_fold(fold, train_loader, val_loader, config, logger):
    """Train a model for one fold."""
    model = get_model(config).to(config.DEVICE)
    criterion = get_criterion(config)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scaler = torch.cuda.amp.GradScaler(enabled=config.USE_AMP)

    best_iou = 0.0
    model_path = os.path.join(config.MODEL_DIR, f'model_fold_{fold}.pth')

    for epoch in range(config.NUM_EPOCHS):
        logger.info(f"Fold {fold}, Epoch {epoch+1}/{config.NUM_EPOCHS}")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, config.DEVICE, config.USE_AMP)
        val_loss, val_iou = validate(model, val_loader, criterion, config.DEVICE, config.NUM_CLASSES)

        logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), model_path)
            logger.info(f"Saved best model for fold {fold} with IoU {best_iou:.4f}")

    return best_iou

def main(args):
    set_random_seeds(config.RANDOM_SEED)

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(config.LOG_DIR, 'training.log')),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)

    logger.info("Starting K-Fold Cross-Validation Training")

    # Load full dataset
    full_dataset = VOCSegmentationDataset(
        root=config.DATA_DIR, year='2012', image_set='trainval', transform=None, num_classes=config.NUM_CLASSES
    )

    kf = KFold(n_splits=config.NUM_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)

    fold_results = []

    for fold, (train_indices, val_indices) in enumerate(kf.split(range(len(full_dataset)))):
        logger.info(f"Training Fold {fold+1}/{config.NUM_FOLDS}")

        # Create subset datasets
        train_dataset = Subset(full_dataset, train_indices)
        val_dataset = Subset(full_dataset, val_indices)

        # Apply transforms
        from dataset import get_transforms
        train_transform = get_transforms(config.IMAGE_SIZE, is_train=True)
        val_transform = get_transforms(config.IMAGE_SIZE, is_train=False)
        train_dataset.dataset.transform = train_transform
        val_dataset.dataset.transform = val_transform

        train_loader = DataLoader(
            train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True
        )

        best_iou = train_fold(fold, train_loader, val_loader, config, logger)
        fold_results.append(best_iou)

    logger.info(f"Training completed. Fold IoUs: {fold_results}")
    logger.info(f"Average IoU: {np.mean(fold_results):.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train K-Fold Ensemble")
    parser.add_argument('--config', type=str, default='config', help='Config module name')
    args = parser.parse_args()

    # Import config dynamically if needed, but for now use the module
    import config
    main(args)