# ============================================================================
# BALANCED CNN: TRANSFER LEARNING WITHOUT AGGRESSIVE TECHNIQUES
# ============================================================================
# This version focuses on BALANCE rather than extreme recall
# Removes: Focal loss, extreme class weights
# Keeps: Transfer learning, good augmentation
# Goal: 60-70% recall with good precision (actually useful!)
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
EPOCHS = 50

TARGET_TRAINING_SAMPLES = 3000  # Moderate augmentation

IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# ----------------------------------------------------------------------------
# STEP 1: Load Images
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 1: Loading Images")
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
# STEP 2: Train/Test Split
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 2: Splitting Data")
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
# STEP 3: MODERATE Augmentation (Not Extreme)
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 3: Moderate Augmentation (Target: 3000 samples)")
print("="*70)

def augment_image_moderate(image):
    """Moderate augmentation - stable and reliable."""
    img = image.copy()
    
    # Flips
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 0)
    
    # Rotation (moderate range)
    angle = np.random.uniform(-15, 15)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h))
    
    # Brightness
    brightness = np.random.uniform(0.8, 1.2)
    img = np.clip(img * brightness, 0, 1)
    
    # Contrast
    contrast = np.random.uniform(0.9, 1.1)
    img = np.clip((img - 0.5) * contrast + 0.5, 0, 1)
    
    # Small noise
    if np.random.rand() > 0.5:
        noise = np.random.normal(0, 0.02, img.shape)
        img = np.clip(img + noise, 0, 1)
    
    return img

# Generate augmented samples
current_samples = len(X_train)
samples_needed = TARGET_TRAINING_SAMPLES - current_samples

print(f"Generating {samples_needed} augmented samples...")

malignant_indices = np.where(y_train == 1)[0]
benign_indices = np.where(y_train == 0)[0]

# BALANCED augmentation (50/50)
malignant_augment = samples_needed // 2
benign_augment = samples_needed - malignant_augment

augmented_images = []
augmented_labels = []

for i in range(malignant_augment):
    idx = np.random.choice(malignant_indices)
    aug_image = augment_image_moderate(X_train[idx])
    augmented_images.append(aug_image)
    augmented_labels.append(1)

for i in range(benign_augment):
    idx = np.random.choice(benign_indices)
    aug_image = augment_image_moderate(X_train[idx])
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
# STEP 4: TRANSFER LEARNING - EfficientNetB0
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 4: Building Model with Transfer Learning")
print("="*70)

print("Loading EfficientNetB0 (pre-trained on ImageNet)...")

base_model = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

print(f"✓ Loaded EfficientNetB0 ({len(base_model.layers)} layers)")

# Freeze early layers
for layer in base_model.layers[:-40]:  # Fine-tune more layers
    layer.trainable = False

trainable_count = sum([1 for layer in base_model.layers if layer.trainable])
print(f"  Trainable layers: {trainable_count}")
print(f"  Frozen layers: {len(base_model.layers) - trainable_count}")

# Build model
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

# Compile with STANDARD binary crossentropy (no focal loss)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),  # Lower LR
    loss='binary_crossentropy',  # Standard loss
    metrics=['accuracy', 
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall'),
             keras.metrics.AUC(name='auc')]
)

print("\n✓ Model compiled")
model.summary()

# ----------------------------------------------------------------------------
# STEP 5: Train with MODERATE Class Weights
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 5: Training")
print("="*70)

# Callbacks
early_stop = EarlyStopping(
    monitor='val_auc',  # Monitor AUC for balance
    patience=15,
    mode='max',
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

# MODERATE class weights (not extreme)
total = len(y_train_aug)
benign_count = np.sum(y_train_aug == 0)
malignant_count = np.sum(y_train_aug == 1)

weight_benign = total / (2 * benign_count)
weight_malignant = total / (2 * malignant_count)  # NO multiplier

class_weights = {0: weight_benign, 1: weight_malignant}

print(f"Class weights (balanced):")
print(f"  Benign: {weight_benign:.3f}")
print(f"  Malignant: {weight_malignant:.3f}")

print("\nStarting training...")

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
# STEP 6: Evaluate with Multiple Thresholds
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 6: Evaluation")
print("="*70)

y_pred_prob = model.predict(X_test, verbose=0)

# Test thresholds focusing on balance
thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
print("\nTesting thresholds:")
print("-" * 90)
print(f"{'Threshold':<12} {'Recall':<10} {'Precision':<12} {'F1-Score':<10} {'Benign Recall':<15}")
print("-" * 90)

best_threshold = 0.5
best_f1 = 0

for threshold in thresholds:
    y_pred = (y_pred_prob > threshold).astype(int).flatten()
    cm = confusion_matrix(y_test, y_pred)
    
    if cm.shape == (2, 2):
        mal_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
        mal_precision = cm[1, 1] / (cm[0, 1] + cm[1, 1]) if (cm[0, 1] + cm[1, 1]) > 0 else 0
        ben_recall = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
        f1 = 2 * (mal_precision * mal_recall) / (mal_precision + mal_recall) if (mal_precision + mal_recall) > 0 else 0
    else:
        mal_recall = mal_precision = ben_recall = f1 = 0
    
    print(f"{threshold:<12.2f} {mal_recall:<10.4f} {mal_precision:<12.4f} {f1:<10.4f} {ben_recall:<15.4f}")
    
    # Pick threshold with best F1 score (balance)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print(f"\n✓ Best threshold: {best_threshold} (F1: {best_f1:.4f})")
print("=" * 90)

# Final predictions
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

if cm.shape == (2, 2):
    mal_recall = cm[1,1]/(cm[1,0]+cm[1,1])
    mal_precision = cm[1,1]/(cm[0,1]+cm[1,1])
    ben_recall = cm[0,0]/(cm[0,0]+cm[0,1])
    
    print(f"\n📊 Key Metrics:")
    print(f"  Malignant Recall: {mal_recall:.4f} ({mal_recall*100:.1f}%)")
    print(f"  Malignant Precision: {mal_precision:.4f} ({mal_precision*100:.1f}%)")
    print(f"  Benign Recall: {ben_recall:.4f} ({ben_recall*100:.1f}%)")
    print(f"\n🏆 vs XGBoost (40% recall): {'+' if mal_recall > 0.4 else ''}{(mal_recall - 0.4)*100:.1f} percentage points")

# Visualization
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign', 'Malignant'],
            yticklabels=['Benign', 'Malignant'])
plt.title(f'Balanced CNN: Transfer Learning\n(Threshold={best_threshold})', 
          fontsize=14, fontweight='bold')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

print("\n" + "="*70)
print("🚀 BALANCED CNN COMPLETE!")
print("="*70)
print("\nKey Changes from Advanced Version:")
print("✓ Removed focal loss (too aggressive)")
print("✓ Removed class weight multiplier")
print("✓ Moderate augmentation (3000 vs 5000)")
print("✓ Lower learning rate (0.0001)")
print("✓ Monitoring AUC for balance")
print(f"\nThis should give BALANCED results, not 100% recall!")
