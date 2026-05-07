import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import VOCSegmentation
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
import logging

logger = logging.getLogger(__name__)

class VOCSegmentationDataset(Dataset):
    """
    PyTorch Dataset for Pascal VOC Segmentation with augmentations.

    Handles corrupted files gracefully by skipping them.
    """

    def __init__(self, root, year='2012', image_set='train', transform=None, num_classes=21):
        """
        Args:
            root (str): Root directory of the VOC dataset.
            year (str): Year of the dataset ('2007', '2012').
            image_set (str): 'train', 'val', or 'trainval'.
            transform: Albumentations transform pipeline.
            num_classes (int): Number of classes.
        """
        self.voc_dataset = VOCSegmentation(root=root, year=year, image_set=image_set, download=False)
        self.transform = transform
        self.num_classes = num_classes
        self.valid_indices = []

        # Filter out corrupted files
        for idx in range(len(self.voc_dataset)):
            try:
                img, mask = self.voc_dataset[idx]
                if img is not None and mask is not None:
                    self.valid_indices.append(idx)
            except Exception as e:
                logger.warning(f"Skipping corrupted file at index {idx}: {e}")

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        img, mask = self.voc_dataset[actual_idx]

        # Convert to numpy arrays
        img = np.array(img)
        mask = np.array(mask)

        # Apply augmentations
        if self.transform:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

        # Ensure mask is long tensor
        mask = torch.tensor(mask, dtype=torch.long)

        return img, mask

def get_transforms(image_size, is_train=True):
    """
    Get albumentations transforms for training or validation.

    Args:
        image_size (tuple): (height, width)
        is_train (bool): Whether for training.

    Returns:
        albumentations.Compose: Transform pipeline.
    """
    if is_train:
        transform = A.Compose([
            A.Resize(height=image_size[0], width=image_size[1]),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=10, p=0.5),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    else:
        transform = A.Compose([
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
    return transform

def get_dataloaders(config, fold_indices=None):
    """
    Get DataLoaders for training and validation.

    For k-fold, use fold_indices to subset the dataset.

    Args:
        config: Configuration object.
        fold_indices (dict): {'train': list, 'val': list} for indices.

    Returns:
        dict: {'train': DataLoader, 'val': DataLoader}
    """
    train_transform = get_transforms(config.IMAGE_SIZE, is_train=True)
    val_transform = get_transforms(config.IMAGE_SIZE, is_train=False)

    if fold_indices is None:
        # Full dataset
        train_dataset = VOCSegmentationDataset(
            root=config.DATA_DIR, year='2012', image_set='train', transform=train_transform, num_classes=config.NUM_CLASSES
        )
        val_dataset = VOCSegmentationDataset(
            root=config.DATA_DIR, year='2012', image_set='val', transform=val_transform, num_classes=config.NUM_CLASSES
        )
    else:
        # Subset for k-fold
        full_train_dataset = VOCSegmentationDataset(
            root=config.DATA_DIR, year='2012', image_set='trainval', transform=None, num_classes=config.NUM_CLASSES
        )
        train_dataset = torch.utils.data.Subset(full_train_dataset, fold_indices['train'])
        val_dataset = torch.utils.data.Subset(full_train_dataset, fold_indices['val'])

        # Apply transforms
        train_dataset.dataset.transform = train_transform
        val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True
    )

    return {'train': train_loader, 'val': val_loader}