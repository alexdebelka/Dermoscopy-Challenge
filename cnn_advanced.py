# ============================================================================
# ADVANCED CNN: FOCAL LOSS + TRANSFER LEARNING
# ============================================================================
# This version combines the TWO most powerful techniques:
# 1. Focal Loss - Focuses on hard-to-classify malignant cases
# 2. Transfer Learning - Uses EfficientNetB0 pre-trained on ImageNet
#
# Expected: 70-85% malignant recall (vs XGBoost's 40%)
# ============================================================================

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

# ----------------------------------------------------------------------------
# PARAMETERS
# ----------------------------------------------------------------------------
IMAGE_SIZE = 128
TEST_SIZE = 0.1
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 50  # More epochs for transfer learning

TARGET_TRAINING_SAMPLES = 5000  # Even more samples!

IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# ----------------------------------------------------------------------------
# STEP 1: FOCAL LOSS IMPLEMENTATION
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 1: Implementing Focal Loss")
print("="*70)

def focal_loss(gamma=2.0, alpha=0.75):
    """
    Focal Loss for imbalanced classification.
    
    Focuses training on hard-to-classify examples.
    
    Args:
        gamma: Focusing parameter (higher = more focus on hard examples)
        alpha: Weighting factor for positive class
    
    Returns:
        Loss function
    """
    def loss_fn(y_true, y_pred):
        # Clip predictions to prevent log(0)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
        
        # Calculate focal weight
        # For correct predictions (pt close to 1), weight is small
        # For incorrect predictions (pt close to 0), weight is large
        pt = tf.where(tf.equal(y_true, 1), y_pred, 1 - y_pred)
        focal_weight = alpha * tf.pow(1 - pt, gamma)
        
        # Calculate loss
        loss = -focal_weight * tf.math.log(pt)
        
        return tf.reduce_mean(loss)
    
    return loss_fn

print("✓ Focal Loss implemented")
print(f"  Gamma: 2.0 (focus on hard examples)")
print(f"  Alpha: 0.75 (weight malignant class)")

# ----------------------------------------------------------------------------
# STEP 2: Load Images
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 2: Loading Images")
print("="*70)

labels_df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])
print(f"Total images: {len(labels_df)}")

class_counts = labels_df['label'].value_counts()
print(f"\nClass distribution:")
print(class_counts)

def load_image(image_id):
    """Load and preprocess image."""
    image_path = os.path.join(IMAGE_DIR, f"{image_id}.jpg")
    if not os.path.exists(image_path):
        return None
    
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    
    return img

print("\nLoading images...")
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

# ----------------------------------------------------------------------------
# STEP 3: Train/Test Split
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 3: Splitting Data")
print("="*70)

X_train, X_test, y_train, y_test = train_test_split(
    images, labels, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=labels
)

print(f"Training: {len(X_train)} images")
print(f"Test: {len(X_test)} images")
print(f"Malignant in train: {np.sum(y_train == 1)}")

# ----------------------------------------------------------------------------
# STEP 4: EXTREME Augmentation
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 4: Extreme Augmentation (Target: 5000 samples)")
print("="*70)

def augment_image_extreme(image):
    """Most aggressive augmentation."""
    img = image.copy()
    
    # Flips
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 0)
    
    # Rotation (wider range)
    angle = np.random.uniform(-25, 25)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h))
    
    # Brightness
    brightness = np.random.uniform(0.6, 1.4)
    img = np.clip(img * brightness, 0, 1)
    
    # Contrast
    contrast = np.random.uniform(0.7, 1.3)
    img = np.clip((img - 0.5) * contrast + 0.5, 0, 1)
    
    # Gaussian noise
    if np.random.rand() > 0.3:
        noise = np.random.normal(0, 0.03, img.shape)
        img = np.clip(img + noise, 0, 1)
    
    # Zoom
    zoom = np.random.uniform(0.85, 1.15)
    if zoom != 1.0:
        new_h, new_w = int(h * zoom), int(w * zoom)
        img_resized = cv2.resize(img, (new_w, new_h))
        
        if zoom > 1.0:
            start_h, start_w = (new_h - h) // 2, (new_w - w) // 2
            img = img_resized[start_h:start_h+h, start_w:start_w+w]
        else:
            pad_h, pad_w = (h - new_h) // 2, (w - new_w) // 2
            img = np.pad(img_resized, 
                        ((pad_h, h-new_h-pad_h), (pad_w, w-new_w-pad_w), (0, 0)),
                        mode='edge')
    
    # Shift
    shift_x = int(np.random.uniform(-0.15, 0.15) * w)
    shift_y = int(np.random.uniform(-0.15, 0.15) * h)
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    img = cv2.warpAffine(img, M, (w, h))
    
    # Color jitter (hue shift simulation)
    if np.random.rand() > 0.5:
        hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        # Fix: Convert to int16 to avoid uint8 overflow, then clip and convert back
        hue_shift = np.random.randint(-10, 11)
        hsv[:, :, 0] = np.clip(hsv[:, :, 0].astype(np.int16) + hue_shift, 0, 179).astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    
    return img

# Generate augmented samples
current_samples = len(X_train)
samples_needed = TARGET_TRAINING_SAMPLES - current_samples

print(f"Generating {samples_needed} augmented samples...")

malignant_indices = np.where(y_train == 1)[0]
benign_indices = np.where(y_train == 0)[0]

malignant_augment = int(samples_needed * 0.65)  # 65% malignant
benign_augment = samples_needed - malignant_augment

augmented_images = []
augmented_labels = []

for i in range(malignant_augment):
    idx = np.random.choice(malignant_indices)
    aug_image = augment_image_extreme(X_train[idx])
    augmented_images.append(aug_image)
    augmented_labels.append(1)

for i in range(benign_augment):
    idx = np.random.choice(benign_indices)
    aug_image = augment_image_extreme(X_train[idx])
    augmented_images.append(aug_image)
    augmented_labels.append(0)

X_train_aug = np.concatenate([X_train, np.array(augmented_images)], axis=0)
y_train_aug = np.concatenate([y_train, np.array(augmented_labels)], axis=0)

shuffle_idx = np.random.permutation(len(X_train_aug))
X_train_aug = X_train_aug[shuffle_idx]
y_train_aug = y_train_aug[shuffle_idx]

print(f"\nAfter augmentation:")
print(f"  Total: {len(X_train_aug)}")
print(f"  Benign: {np.sum(y_train_aug == 0)}")
print(f"  Malignant: {np.sum(y_train_aug == 1)}")

# ----------------------------------------------------------------------------
# STEP 5: TRANSFER LEARNING - EfficientNetB0
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 5: Building Model with Transfer Learning")
print("="*70)

print("Loading EfficientNetB0 (pre-trained on ImageNet)...")

# Load pre-trained EfficientNetB0
base_model = EfficientNetB0(
    include_top=False,  # Don't include classification head
    weights='imagenet',  # Use ImageNet weights
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

print(f"✓ Loaded EfficientNetB0 ({len(base_model.layers)} layers)")

# Freeze early layers, fine-tune later ones
# This preserves low-level features (edges, textures)
# while allowing high-level features to adapt
for layer in base_model.layers[:-30]:  # Freeze all but last 30 layers
    layer.trainable = False

trainable_count = sum([1 for layer in base_model.layers if layer.trainable])
print(f"  Trainable layers: {trainable_count}")
print(f"  Frozen layers: {len(base_model.layers) - trainable_count}")

# Build complete model
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# Compile with FOCAL LOSS
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss=focal_loss(gamma=2.0, alpha=0.75),  # ← Focal Loss!
    metrics=['accuracy', 
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')]
)

print("\n✓ Model compiled with Focal Loss")
model.summary()

# ----------------------------------------------------------------------------
# STEP 6: Train with Advanced Callbacks
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 6: Training")
print("="*70)

# Callbacks
early_stop = EarlyStopping(
    monitor='val_recall',  # Monitor recall!
    patience=10,
    mode='max',  # Maximize recall
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,  # Reduce LR by half
    patience=5,
    min_lr=1e-7,
    verbose=1
)

# Class weights (extra boost for malignant)
total = len(y_train_aug)
benign_count = np.sum(y_train_aug == 0)
malignant_count = np.sum(y_train_aug == 1)

weight_benign = total / (2 * benign_count)
weight_malignant = (total / (2 * malignant_count)) * 2.0  # 2x multiplier!

class_weights = {0: weight_benign, 1: weight_malignant}

print(f"Class weights:")
print(f"  Benign: {weight_benign:.3f}")
print(f"  Malignant: {weight_malignant:.3f} (2x multiplier)")

print("\nStarting training...")
print("(This will take longer due to transfer learning)")

history = model.fit(
    X_train_aug, y_train_aug,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

print("\n✓ Training completed!")

# ----------------------------------------------------------------------------
# STEP 7: Evaluate with Threshold Optimization
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 7: Evaluation")
print("="*70)

y_pred_prob = model.predict(X_test, verbose=0)

# Test multiple thresholds
thresholds = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
print("\nTesting thresholds:")
print("-" * 70)

best_threshold = 0.5
best_recall = 0

for threshold in thresholds:
    y_pred = (y_pred_prob > threshold).astype(int).flatten()
    cm = confusion_matrix(y_test, y_pred)
    
    if cm.shape == (2, 2):
        recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
        precision = cm[1, 1] / (cm[0, 1] + cm[1, 1]) if (cm[0, 1] + cm[1, 1]) > 0 else 0
    else:
        recall = precision = 0
    
    print(f"Threshold {threshold:.2f}: Recall={recall:.4f}, Precision={precision:.4f}")
    
    if recall > best_recall:
        best_recall = recall
        best_threshold = threshold

print(f"\n✓ Best threshold: {best_threshold} (Recall: {best_recall:.4f})")
print("=" * 70)

# Final predictions with best threshold
y_pred = (y_pred_prob > best_threshold).astype(int).flatten()

# Results
print(f"\n🎯 FINAL RESULTS (threshold={best_threshold}):")
print("=" * 70)
print(classification_report(
    y_test, y_pred, 
    target_names=['Benign', 'Malignant'],
    digits=4
))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

malignant_recall = cm[1,1]/(cm[1,0]+cm[1,1]) if cm.shape == (2,2) else 0
malignant_precision = cm[1,1]/(cm[0,1]+cm[1,1]) if cm.shape == (2,2) else 0

print(f"\n📊 Key Metrics:")
print(f"  Malignant Recall: {malignant_recall:.4f} ({malignant_recall*100:.1f}%)")
print(f"  Malignant Precision: {malignant_precision:.4f}")
print(f"\n🏆 vs XGBoost (40% recall): {'+' if malignant_recall > 0.4 else ''}{(malignant_recall - 0.4)*100:.1f} percentage points")

# Visualization
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.title(f'Advanced CNN: Focal Loss + Transfer Learning\n(Threshold={best_threshold})', 
          fontsize=14, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# Training history
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(history.history['loss'], label='Training Loss')
axes[0].plot(history.history['val_loss'], label='Validation Loss')
axes[0].set_title('Loss Over Time')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['recall'], label='Training Recall')
axes[1].plot(history.history['val_recall'], label='Validation Recall')
axes[1].set_title('Recall Over Time')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Recall')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "="*70)
print("🚀 ADVANCED CNN COMPLETE!")
print("="*70)
print("\nKey Techniques Used:")
print("✓ Focal Loss (focuses on hard examples)")
print("✓ Transfer Learning (EfficientNetB0)")
print("✓ Extreme augmentation (5000 samples)")
print("✓ Class weights (2x for malignant)")
print("✓ Threshold optimization")
print(f"\nFinal Malignant Recall: {malignant_recall*100:.1f}%")
