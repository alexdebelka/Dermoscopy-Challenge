"""
================================================================================
STARDIST TRAINING - BEGINNER FRIENDLY VERSION (NO DATA LEAKAGE)
================================================================================
A simple, easy-to-understand StarDist implementation for skin lesion segmentation.

CORRECT ORDER TO AVOID DATA LEAKAGE:
    1. Load data
    2. Split into train/validation FIRST
    3. Oversample training data ONLY
    4. Augment training data ONLY
    5. Train model

Requirements:
    pip install stardist csbdeep tensorflow

How to run:
    python train.py
================================================================================
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.io import imread
from skimage.transform import resize
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# StarDist
from stardist.models import Config2D, StarDist2D
from stardist.matching import matching_dataset
from csbdeep.utils import normalize

# ============================================================================
# STEP 1: CONFIGURATION - Edit these paths for your system
# ============================================================================

# Where are your images and masks?
IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
MASK_DIR = '/Users/alexdebelka/Downloads/masks 2'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# Where to save the trained model
MODEL_DIR = 'stardist_model'
MODEL_NAME = 'skin_lesion_stardist'

# Training settings
IMAGE_SIZE = (256, 256)   # Images will be resized to this
TRAIN_SPLIT = 0.9         # 90% training, 10% validation
EPOCHS = 3                # Number of training epochs
BATCH_SIZE = 4            # Reduce if you run out of memory

# ============================================================================
# STEP 2: LOAD DATA
# ============================================================================

def load_data():
    """Load all images and masks into memory."""
    
    print("=" * 60)
    print("STEP 1: LOADING DATA")
    print("=" * 60)
    
    # Read the labels file
    df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])
    print(f"Found {len(df)} entries in labels file")
    
    images = []
    masks = []
    labels = []
    
    print("Loading images and masks...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_id = row['image_id']
        label = row['label']
        
        img_path = os.path.join(IMAGE_DIR, f"{img_id}.jpg")
        mask_path = os.path.join(MASK_DIR, f"{img_id}_Segmentation.png")
        
        # Skip if files don't exist
        if not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue
        
        # Load image
        img = imread(img_path)
        if img.ndim == 2:  # Grayscale -> RGB
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[-1] == 4:  # RGBA -> RGB
            img = img[..., :3]
        
        # Load mask
        mask = imread(mask_path)
        
        # Resize both
        img = resize(img, IMAGE_SIZE, preserve_range=True).astype(np.uint8)
        mask = resize(mask, IMAGE_SIZE, preserve_range=True, order=0).astype(np.uint16)
        
        # Normalize image (standard for StarDist)
        img = normalize(img, 1, 99.8, axis=(0, 1))
        
        images.append(img)
        masks.append(mask)
        labels.append(1 if label == 'malignant' else 0)
    
    images = np.array(images)
    masks = np.array(masks)
    labels = np.array(labels)
    
    print(f"\nLoaded {len(images)} image-mask pairs")
    print(f"Image shape: {images[0].shape}")
    print(f"Mask shape: {masks[0].shape}")
    print(f"Malignant: {sum(labels)}, Benign: {len(labels) - sum(labels)}")
    
    return images, masks, labels


# ============================================================================
# STEP 3: TRAIN/VALIDATION SPLIT (DO THIS FIRST!)
# ============================================================================

def split_data(X, Y, labels):
    """Split data into training and validation sets BEFORE any augmentation."""
    
    print("\n" + "=" * 60)
    print("STEP 2: SPLITTING DATA (before oversampling/augmentation)")
    print("=" * 60)
    
    # Stratified split (keeps malignant/benign ratio in both sets)
    X_train, X_val, Y_train, Y_val, labels_train, labels_val = train_test_split(
        X, Y, labels,
        test_size=1 - TRAIN_SPLIT,
        stratify=labels,
        random_state=42
    )
    
    print(f"Training: {len(X_train)} samples")
    print(f"  - Malignant: {sum(labels_train)}, Benign: {len(labels_train) - sum(labels_train)}")
    print(f"Validation: {len(X_val)} samples")
    print(f"  - Malignant: {sum(labels_val)}, Benign: {len(labels_val) - sum(labels_val)}")
    
    return X_train, X_val, Y_train, Y_val, labels_train


# ============================================================================
# STEP 4: OVERSAMPLE MALIGNANT CASES (TRAINING ONLY!)
# ============================================================================

def oversample_malignant(X, Y, labels):
    """Duplicate malignant samples to balance the TRAINING dataset only."""
    
    print("\n" + "=" * 60)
    print("STEP 3: OVERSAMPLING MALIGNANT CASES (training data only)")
    print("=" * 60)
    
    mal_idx = np.where(labels == 1)[0]
    ben_idx = np.where(labels == 0)[0]
    
    print(f"Before: Malignant={len(mal_idx)}, Benign={len(ben_idx)}")
    
    # How many times to duplicate malignant samples?
    ratio = len(ben_idx) // len(mal_idx) if len(mal_idx) > 0 else 1
    if ratio > 1:
        # Duplicate malignant samples
        X_mal_extra = np.repeat(X[mal_idx], ratio - 1, axis=0)
        Y_mal_extra = np.repeat(Y[mal_idx], ratio - 1, axis=0)
        
        X = np.concatenate([X, X_mal_extra], axis=0)
        Y = np.concatenate([Y, Y_mal_extra], axis=0)
        
        print(f"After oversampling: {len(X)} training samples")
    else:
        print("No oversampling needed (classes already balanced)")
    
    # Shuffle
    shuffle_idx = np.random.permutation(len(X))
    X = X[shuffle_idx]
    Y = Y[shuffle_idx]
    
    return X, Y


# ============================================================================
# STEP 5: SIMPLE AUGMENTATION (TRAINING ONLY!)
# ============================================================================

def augment_data(X, Y):
    """Apply simple augmentations to TRAINING data only."""
    
    print("\n" + "=" * 60)
    print("STEP 4: AUGMENTING DATA (training data only)")
    print("=" * 60)
    
    X_aug = []
    Y_aug = []
    
    for img, mask in zip(X, Y):
        # Original
        X_aug.append(img)
        Y_aug.append(mask)
        
        # Horizontal flip
        X_aug.append(np.fliplr(img))
        Y_aug.append(np.fliplr(mask))
        
        # Vertical flip
        X_aug.append(np.flipud(img))
        Y_aug.append(np.flipud(mask))
        
        # 90 degree rotation
        X_aug.append(np.rot90(img))
        Y_aug.append(np.rot90(mask))
    
    X_aug = np.array(X_aug)
    Y_aug = np.array(Y_aug)
    
    print(f"Augmented from {len(X)} to {len(X_aug)} training samples")
    
    return X_aug, Y_aug


# ============================================================================
# STEP 6: CREATE AND TRAIN MODEL
# ============================================================================

def train_model(X_train, Y_train, X_val, Y_val):
    """Create and train StarDist model."""
    
    print("\n" + "=" * 60)
    print("STEP 5: TRAINING STARDIST MODEL")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Configure StarDist
    config = Config2D(
        n_rays=32,
        grid=(2, 2),
        n_channel_in=3,
        train_patch_size=IMAGE_SIZE,
        train_batch_size=BATCH_SIZE,
    )
    
    print(f"\nModel configuration:")
    print(f"  - n_rays: {config.n_rays}")
    print(f"  - grid: {config.grid}")
    print(f"  - patch_size: {config.train_patch_size}")
    print(f"  - batch_size: {config.train_batch_size}")
    
    # Create model
    model = StarDist2D(config, name=MODEL_NAME, basedir=MODEL_DIR)
    
    # Train!
    print(f"\nStarting training for {EPOCHS} epochs...")
    print("-" * 60)
    
    model.train(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=EPOCHS,
        steps_per_epoch=max(1, len(X_train) // BATCH_SIZE),
    )
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print(f"Model saved to: {MODEL_DIR}/{MODEL_NAME}")
    print("=" * 60)
    
    return model


# ============================================================================
# STEP 7: EVALUATE MODEL
# ============================================================================

def evaluate_model(model, X_val, Y_val):
    """Evaluate trained model on validation set."""
    
    print("\n" + "=" * 60)
    print("STEP 6: EVALUATING MODEL")
    print("=" * 60)
    
    # Get predictions
    Y_pred = []
    print("Running predictions on validation set...")
    for img in tqdm(X_val):
        labels, _ = model.predict_instances(img)
        Y_pred.append(labels)
    
    # Compute metrics
    # Convert to list of integer arrays (required by matching_dataset)
    Y_val_list = [y.astype(np.int32) for y in Y_val]
    stats = matching_dataset(Y_val_list, Y_pred, thresh=0.5, show_progress=False)
    
    print("\n📊 VALIDATION METRICS:")
    print("-" * 40)
    print(f"  Precision:        {stats.precision:.4f}")
    print(f"  Recall:           {stats.recall:.4f}")
    print(f"  F1 Score:         {stats.f1:.4f}")
    print(f"  Panoptic Quality: {stats.panoptic_quality:.4f}")
    print(f"  Accuracy:         {stats.accuracy:.4f}")
    print("-" * 40)
    
    return stats


# ============================================================================
# STEP 8: VISUALIZE RESULTS
# ============================================================================

def visualize_predictions(model, X_val, Y_val, n_samples=4):
    """Show some example predictions."""
    
    print("\n" + "=" * 60)
    print("STEP 7: VISUALIZING PREDICTIONS")
    print("=" * 60)
    
    fig, axes = plt.subplots(n_samples, 3, figsize=(12, 4 * n_samples))
    
    for i in range(n_samples):
        # Get random sample
        idx = np.random.randint(len(X_val))
        img = X_val[idx]
        mask_true = Y_val[idx]
        
        # Predict
        mask_pred, _ = model.predict_instances(img)
        
        # Plot
        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Input Image")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask_true, cmap='viridis')
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(mask_pred, cmap='viridis')
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'predictions.png'), dpi=150)
    print(f"Saved visualization to {MODEL_DIR}/predictions.png")
    plt.show()


# ============================================================================
# MAIN - Run everything in the CORRECT ORDER (no data leakage!)
# ============================================================================

if __name__ == "__main__":
    
    print("\n" + "=" * 60)
    print("🔬 STARDIST SKIN LESION SEGMENTATION")
    print("    (Fixed: No Data Leakage)")
    print("=" * 60)
    
    # 1. Load all data
    X, Y, labels = load_data()
    
    # 2. SPLIT FIRST (before any augmentation/oversampling)
    X_train, X_val, Y_train, Y_val, labels_train = split_data(X, Y, labels)
    
    # 3. Oversample ONLY training data
    X_train, Y_train = oversample_malignant(X_train, Y_train, labels_train)
    
    # 4. Augment ONLY training data
    X_train, Y_train = augment_data(X_train, Y_train)
    
    # 5. Train model
    model = train_model(X_train, Y_train, X_val, Y_val)
    
    # 6. Evaluate on CLEAN validation set
    stats = evaluate_model(model, X_val, Y_val)
    
    # 7. Visualize
    visualize_predictions(model, X_val, Y_val)
    
    print("\n✅ ALL DONE!")
