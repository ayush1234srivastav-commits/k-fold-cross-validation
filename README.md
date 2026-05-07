# K-Fold Cross-Validation Ensemble

## Project Overview
This project implements a K-Fold Cross-Validation Ensemble for Semantic Segmentation using U-Net with MobileNet-V3 backbone and Focal Loss. The ensemble trains 5 lightweight models on different data splits and averages their outputs to achieve high IoU (>80) while maintaining inference speed under 50ms per image.

## Architecture & Strategy
- **Core Architecture**: U-Net with Focal Loss, MobileNet-V3 backbone
- **Dataset Strategy**: Pascal VOC 2012 Segmentation (21 classes including background)
- **Primary Constraints**: Inference speed strictly < 50ms per image, target IoU > 80
- **Ensemble Approach**: Train 5 models on different k-fold splits and average predictions

## Setup Environment

### Prerequisites
- Python 3.8+
- PyTorch 1.9+
- CUDA (recommended for GPU acceleration)

### Install Dependencies
```bash
pip install torch torchvision torchaudio
pip install albumentations scikit-learn tqdm matplotlib seaborn
```

### Download Dataset
1. Download Pascal VOC 2012 dataset from the official website: http://host.robots.ox.ac.uk/pascal/VOC/voc2012/
2. Extract the dataset to `data/` directory in the project root.
   - The directory structure should be:
     ```
     data/
     ├── VOCdevkit/
     │   └── VOC2012/
     │       ├── JPEGImages/
     │       ├── SegmentationClass/
     │       └── ...
     ```

Alternatively, set `download=True` in `dataset.py` for automatic download (may require torchvision).

## Training

### Run Training
```bash
python train.py
```

This will perform 5-fold cross-validation, training one model per fold. Each model is saved in `models/` directory as `model_fold_{fold}.pth`.

### Training Details
- Uses Focal Loss for handling class imbalance
- Implements Automatic Mixed Precision (AMP) for faster training
- Saves the best model per fold based on validation IoU
- Logs training progress to `logs/training.log`

## Inference & Evaluation

### Run Inference
```bash
python test.py
```

This will:
- Load all 5 trained models
- Perform ensemble inference on the validation set
- Measure average inference time per image
- Calculate mean IoU and generate confusion matrix
- Save confusion matrix plot to `results/confusion_matrix.png`

### Expected Performance
- Mean IoU > 80
- Average inference time < 50ms per image

## Configuration
All hyperparameters are centralized in `config.py`. Key parameters:
- `NUM_FOLDS`: Number of folds (5)
- `BATCH_SIZE`: Batch size for training (8)
- `LEARNING_RATE`: Learning rate (1e-4)
- `NUM_EPOCHS`: Number of epochs per fold (50)
- `IMAGE_SIZE`: Input image size (256x256)
- `USE_AMP`: Enable Automatic Mixed Precision (True)
- `FREEZE_BACKBONE`: Freeze MobileNetV3 backbone (False)

## File Structure
```
.
├── config.py          # Centralized configuration
├── dataset.py         # Dataset and DataLoader implementation
├── model.py           # U-Net model with MobileNetV3 backbone and Focal Loss
├── train.py           # K-fold training script
├── test.py            # Ensemble inference and evaluation
├── README.md          # This file
├── models/            # Saved model checkpoints
├── logs/              # Training logs
└── results/           # Evaluation results
```

## Hardware Optimizations
- Uses PyTorch AMP for mixed precision training
- Pin memory and multiple workers for data loading
- GPU acceleration if available
- Lightweight MobileNetV3 backbone for fast inference

## Troubleshooting
- Ensure dataset is properly downloaded and extracted
- Check GPU memory if training fails
- Adjust batch size if out of memory
- For inference speed issues, consider model quantization or ONNX export

## License
This project is for educational purposes. Please cite original papers for U-Net, Focal Loss, and MobileNetV3.