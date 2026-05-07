import os
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import time
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from config import *
from dataset import get_dataloaders
from model import get_model

def load_models(config):
    """Load all trained models for ensemble."""
    models = []
    for fold in range(config.NUM_FOLDS):
        model_path = os.path.join(config.MODEL_DIR, f'model_fold_{fold}.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file {model_path} not found. Train the models first.")
        model = get_model(config)
        model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
        model.to(config.DEVICE)
        model.eval()
        models.append(model)
    return models

def ensemble_predict(models, image, device):
    """Average predictions from all models."""
    with torch.no_grad():
        outputs = []
        for model in models:
            output = model(image.unsqueeze(0).to(device))
            outputs.append(output)
        # Average logits
        avg_output = torch.mean(torch.stack(outputs), dim=0)
        pred = torch.argmax(avg_output, dim=1).squeeze(0)
    return pred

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
            ious.append(float('nan'))
        else:
            ious.append((intersection / union).item())
    return np.nanmean(ious)

def test_inference_time(models, dataloader, device, num_samples=100):
    """Measure average inference time per image."""
    times = []
    with torch.no_grad():
        for i, (images, _) in enumerate(dataloader):
            if i >= num_samples:
                break
            image = images[0].unsqueeze(0).to(device)  # Take first image
            start_time = time.perf_counter()
            _ = ensemble_predict(models, image.squeeze(0), device)
            end_time = time.perf_counter()
            times.append((end_time - start_time) * 1000)  # ms

    avg_time = np.mean(times)
    print(f"Average inference time per image: {avg_time:.2f} ms")
    if avg_time >= 50:
        print("Warning: Inference time exceeds 50ms constraint.")
    else:
        print("Inference time meets the <50ms constraint.")
    return avg_time

def evaluate(models, dataloader, device, num_classes):
    """Evaluate the ensemble on the test set."""
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Evaluating"):
            images, masks = images.to(device), masks.to(device)
            batch_preds = []
            for img in images:
                pred = ensemble_predict(models, img, device)
                batch_preds.append(pred.cpu().numpy())
            preds = np.stack(batch_preds)
            all_preds.extend(preds.flatten())
            all_targets.extend(masks.cpu().numpy().flatten())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Calculate IoU
    mean_iou = calculate_iou(torch.tensor(all_preds), torch.tensor(all_targets), num_classes)
    print(f"Mean IoU: {mean_iou:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds, labels=range(num_classes))
    print("Confusion Matrix:")
    print(cm)

    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(config.RESULTS_DIR, 'confusion_matrix.png'))
    plt.show()

    # Classification report
    report = classification_report(all_targets, all_preds, labels=range(num_classes), target_names=[f'Class {i}' for i in range(num_classes)])
    print("Classification Report:")
    print(report)

    return mean_iou, cm

def main():
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("Starting Ensemble Evaluation")

    # Load models
    models = load_models(config)

    # Get test dataloader
    dataloaders = get_dataloaders(config)
    test_loader = dataloaders['val']  # Assuming val is test for simplicity

    # Measure inference time
    avg_time = test_inference_time(models, test_loader, config.DEVICE)

    # Evaluate
    mean_iou, cm = evaluate(models, test_loader, config.DEVICE, config.NUM_CLASSES)

    logger.info(f"Evaluation completed. Mean IoU: {mean_iou:.4f}, Avg Inference Time: {avg_time:.2f} ms")

if __name__ == "__main__":
    main()