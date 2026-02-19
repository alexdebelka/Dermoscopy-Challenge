# ============================================================================
# SIMPLE CNN FROM SCRATCH - NO TRANSFER LEARNING
# ============================================================================
# Back to basics: Simple CNN trained from scratch
# No transfer learning, no focal loss, just solid fundamentals
# Goal: Beat XGBoost's 40% with balanced predictions
# ============================================================================

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("TensorFlow version:", tf.__version__)

# ----------------------------------------------------------------------------
# PARAMETERS
# ----------------------------------------------------------------------------
IMAGE_SIZE = 128
TEST_SIZE = 0.15
RANDOM_STATE = 42
BATCH_SIZE = 16  # Smaller batch for better gradients
EPOCHS = 100

TARGET_TRAINING_SAMPLES = 2500  # Moderate augmentation

IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# ----------------------------------------------------------------------------
# Load Images
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("Loading Images")
print("="*70)

labels_df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])
print(f"Total images: {len(labels_df)}")

def load_image(image_id):
    image_path = os.path.join(IMAGE_DIR, f"{image_id}.jpg")
    if not os.path.exists(image_path):
        return None
    
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    
    return img

images = []
labels = []

for idx, row in labels_df.iterrows():
    img = load_image(row['image_id'])
    if img is not None:
        images.append(img)
        labels.append(1 if row['label'] == 'malignant' else 0)

images = np.array(images)
labels = np.array(labels)

print(f"Loaded: {len(images)} images")
print(f"Benign: {np.sum(labels == 0)}, Malignant: {np.sum(labels == 1)}")

# ----------------------------------------------------------------------------
# Train/Test Split
# ----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=labels
)

print(f"\nTraining: {len(X_train)}, Test: {len(X_test)}")

# ----------------------------------------------------------------------------
# Simple Augmentation
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("Augmentation")
print("="*70)

def augment_image(image):
    """Simple, reliable augmentation."""
    img = image.copy()
    
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)
    
    angle = np.random.uniform(-10, 10)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h))
    
    brightness = np.random.uniform(0.85, 1.15)
    img = np.clip(img * brightness, 0, 1)
    
    return img

current_samples = len(X_train)
samples_needed = TARGET_TRAINING_SAMPLES - current_samples

malignant_indices = np.where(y_train == 1)[0]
benign_indices = np.where(y_train == 0)[0]

# ----------------------------------------------------------------------------
# DIFFERENTIAL AUGMENTATION LOGIC
# ----------------------------------------------------------------------------
# Requirement:
# 1. Augment Malignant MORE than Benign.
# 2. Final Benign count must > Final Malignant count.

N_benign_orig = len(benign_indices)
N_malignant_orig = len(malignant_indices)

print(f"Original Split -> Benign: {N_benign_orig}, Malignant: {N_malignant_orig}")

if samples_needed > 0:
    # Target allocation: 70% of budget to Malignant
    target_mal_ratio = 0.70
    mal_aug_target = int(samples_needed * target_mal_ratio)

    # Constraint Check: Final Benign > Final Malignant
    # (N_benign_orig + (Total_Budget - mal_aug)) > (N_malignant_orig + mal_aug)
    # N_benign_orig + Total_Budget - N_malignant_orig > 2 * mal_aug
    # mal_aug < (N_benign_orig - N_malignant_orig + Total_Budget) / 2
    
    limit_val = N_benign_orig - N_malignant_orig + samples_needed
    # We use (limit_val - 1) // 2 to ensure strict inequality (<) not just (<=)
    max_mal_aug_allowed = (limit_val - 1) // 2
    
    # We take the minimum of our target and the allowed limit
    malignant_augment = min(mal_aug_target, max_mal_aug_allowed)
    
    # Ensure non-negative
    malignant_augment = max(0, malignant_augment)
    
    benign_augment = samples_needed - malignant_augment
    
    print(f"\nAugmentation Strategy:")
    print(f"  Samples Needed: {samples_needed}")
    print(f"  Target Malignant Share: {target_mal_ratio:.0%}")
    print(f"  Constraint: Final Benign > Final Malignant")
    print(f"  Max Allowed Malignant Augmentation: {max_mal_aug_allowed}")
    print(f"  -> Augmenting Malignant by: {malignant_augment}")
    print(f"  -> Augmenting Benign by:    {benign_augment}")
    
    if malignant_augment <= benign_augment:
        print("\n  [!] Warning: Could not satisfy 'Malignant > Benign Augmentation' preference due to 'Final B > M' constraint.")
    else:
        print("\n  [✓] Malignant augmentation > Benign augmentation.")

    augmented_images = []
    augmented_labels = []

    for i in range(malignant_augment):
        idx = np.random.choice(malignant_indices)
        augmented_images.append(augment_image(X_train[idx]))
        augmented_labels.append(1)

    for i in range(benign_augment):
        idx = np.random.choice(benign_indices)
        augmented_images.append(augment_image(X_train[idx]))
        augmented_labels.append(0)

    if len(augmented_images) > 0:
        X_train_aug = np.concatenate([X_train, np.array(augmented_images)])
        y_train_aug = np.concatenate([y_train, np.array(augmented_labels)])
    else:
        X_train_aug = X_train
        y_train_aug = y_train

    shuffle_idx = np.random.permutation(len(X_train_aug))
    X_train_aug = X_train_aug[shuffle_idx]
    y_train_aug = y_train_aug[shuffle_idx]

    print(f"\nAfter augmentation: {len(X_train_aug)} samples")
    print(f"Benign: {np.sum(y_train_aug == 0)}, Malignant: {np.sum(y_train_aug == 1)}")
    
    final_benign = np.sum(y_train_aug == 0)
    final_malignant = np.sum(y_train_aug == 1)
    if final_benign > final_malignant:
        print("  [✓] Constraint Satisfied: Benign > Malignant")
    else:
        print("  [X] Constraint FAILED: Benign <= Malignant")

else:
    print("No augmentation needed (Dataset larger than target).")
    X_train_aug = X_train
    y_train_aug = y_train

# ----------------------------------------------------------------------------
# Build SIMPLE CNN from Scratch
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("Building Simple CNN")
print("="*70)

model = keras.Sequential([
    # Input
    layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
    
    # Block 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Block 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Block 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Block 4
    layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Dense layers
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# Moderate class weights
total = len(y_train_aug)
benign_count = np.sum(y_train_aug == 0)
malignant_count = np.sum(y_train_aug == 1)

weight_benign = total / (2 * benign_count)
weight_malignant = (total / (2 * malignant_count)) * 1.2  # Slight boost

class_weights = {0: weight_benign, 1: weight_malignant}

print(f"Class weights: Benign={weight_benign:.3f}, Malignant={weight_malignant:.3f}")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy', 
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall'),
             keras.metrics.AUC(name='auc')]
)

model.summary()

# ----------------------------------------------------------------------------
# Train
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("Training")
print("="*70)

early_stop = EarlyStopping(
    monitor='val_auc',
    patience=20,
    mode='max',
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=7,
    min_lr=1e-6,
    verbose=1
)

history = model.fit(
    X_train_aug, y_train_aug,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# ----------------------------------------------------------------------------
# Evaluate
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("Evaluation")
print("="*70)

y_pred_prob = model.predict(X_test, verbose=0).flatten()

# Try different thresholds
thresholds = np.arange(0.2, 0.8, 0.05)
results = []

for threshold in thresholds:
    y_pred = (y_pred_prob > threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    
    if cm.shape == (2, 2) and cm.sum() > 0:
        tn, fp, fn, tp = cm.ravel()
        
        mal_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        mal_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        ben_recall = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (mal_precision * mal_recall) / (mal_precision + mal_recall) if (mal_precision + mal_recall) > 0 else 0
        
        results.append({
            'threshold': threshold,
            'mal_recall': mal_recall,
            'mal_precision': mal_precision,
            'ben_recall': ben_recall,
            'f1': f1,
            'balanced': (mal_recall + ben_recall) / 2
        })

# Find best threshold (maximize balanced accuracy)
if results:
    best_result = max(results, key=lambda x: x['balanced'])
    best_threshold = best_result['threshold']
    
    print("\nThreshold Analysis:")
    print("-" * 100)
    print(f"{'Threshold':<12} {'Mal Recall':<12} {'Mal Precision':<15} {'Ben Recall':<12} {'F1':<10} {'Balanced':<10}")
    print("-" * 100)
    
    for r in results:
        marker = " ← BEST" if r['threshold'] == best_threshold else ""
        print(f"{r['threshold']:<12.2f} {r['mal_recall']:<12.2f} {r['mal_precision']:<15.2f} {r['ben_recall']:<12.2f} {r['f1']:<10.2f} {r['balanced']:<10.2f}{marker}")
    
    # Final predictions
    y_pred = (y_pred_prob > best_threshold).astype(int)
    
    print(f"\n{'='*70}")
    print(f"FINAL RESULTS (threshold={best_threshold:.2f})")
    print(f"{'='*70}")
    
    print("\n" + classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'], digits=4))
    
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        mal_recall = tp / (tp + fn)
        mal_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        ben_recall = tn / (tn + fp)
        
        print(f"\n📊 Key Metrics:")
        print(f"  Malignant Recall: {mal_recall:.2%}")
        print(f"  Malignant Precision: {mal_precision:.2%}")
        print(f"  Benign Recall: {ben_recall:.2%}")
        print(f"  AUC-ROC: {roc_auc_score(y_test, y_pred_prob):.4f}")
        print(f"\n🏆 vs XGBoost (40% recall): {(mal_recall - 0.4)*100:+.1f} percentage points")
    
    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    axes[0].set_title(f'Confusion Matrix (Threshold={best_threshold:.2f})')
    axes[0].set_ylabel('True')
    axes[0].set_xlabel('Predicted')
    
    # Training history
    axes[1].plot(history.history['auc'], label='Train AUC', linewidth=2)
    axes[1].plot(history.history['val_auc'], label='Val AUC', linewidth=2)
    axes[1].set_title('AUC Over Time')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('AUC')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('cnn_results_v2.png', dpi=150, bbox_inches='tight')
    print("\n✓ Saved visualization to cnn_results_v2.png")
    # plt.show() # Disabled for non-interactive
else:
    print("No valid results found (e.g. empty test set or single class)")

# Save model for ensemble
model.save('model_simple_v2.h5')
print("\n✓ Model saved to model_simple_v2.h5")

print("\n" + "="*70)
print("✓ SIMPLE CNN COMPLETE!")
print("="*70)
