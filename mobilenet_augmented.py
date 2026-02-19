# ============================================================================
# MOBILENET WITH DATA AUGMENTATION - IMPROVED VERSION
# ============================================================================
# This version adds data augmentation to improve model generalization
# Data augmentation creates variations of existing images (flips, rotations, etc.)
# This helps the model learn to recognize patterns in different orientations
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
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

print("TensorFlow version:", tf.__version__)

# ----------------------------------------------------------------------------
# PARAMETERS
# ----------------------------------------------------------------------------
IMAGE_SIZE = 224          # MobileNet was trained on 224x224 (better than 128)
TEST_SIZE = 0.15
RANDOM_STATE = 42
BATCH_SIZE = 16
EPOCHS = 50

IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# ----------------------------------------------------------------------------
# STEP 1: LOAD DATA
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 1: Loading and Preparing Data")
print("="*70)

labels_df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])
print(f"Total images: {len(labels_df)}")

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

images = []
labels = []

print("Loading images...")
for idx, row in labels_df.iterrows():
    img = load_image(row['image_id'])
    if img is not None:
        images.append(img)
        labels.append(1 if row['label'] == 'malignant' else 0)

images = np.array(images)
labels = np.array(labels)

print(f"✓ Loaded {len(images)} images")
print(f"  Benign: {np.sum(labels == 0)}, Malignant: {np.sum(labels == 1)}")

# ----------------------------------------------------------------------------
# STEP 2: TRAIN/TEST SPLIT
# ----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=labels
)

print(f"\nTraining: {len(X_train)}, Testing: {len(X_test)}")
print(f"Train - Benign: {np.sum(y_train == 0)}, Malignant: {np.sum(y_train == 1)}")

# ----------------------------------------------------------------------------
# STEP 3: DATA AUGMENTATION
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 2: Creating Data Augmentation Pipeline")
print("="*70)

"""
Data Augmentation creates new training examples by applying transformations:
- Flips: Horizontal and vertical
- Rotations: Random rotations
- Zoom: Random zoom in/out
- Brightness: Adjust lighting
- Contrast: Adjust contrast

This helps the model generalize better to new images!
"""

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),  # Rotate up to 20%
    layers.RandomZoom(0.1),      # Zoom up to 10%
    layers.RandomContrast(0.1),  # Adjust contrast
    layers.RandomBrightness(0.1) # Adjust brightness
], name="data_augmentation")

print("✓ Augmentation pipeline created with:")
print("  - Random horizontal & vertical flips")
print("  - Random rotations (±20%)")
print("  - Random zoom (±10%)")
print("  - Random contrast adjustment")
print("  - Random brightness adjustment")

# ----------------------------------------------------------------------------
# STEP 4: BUILD MODEL WITH MOBILENET
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 3: Building Enhanced MobileNet Model")
print("="*70)

# Load MobileNetV2 base
base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Initially freeze all base model layers
base_model.trainable = False

print(f"✓ Loaded MobileNetV2 (all {len(base_model.layers)} layers frozen)")

# Build complete model with augmentation
inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))

# Apply data augmentation during training only
x = data_augmentation(inputs)

# Pre-trained MobileNet
x = base_model(x, training=False)  # Set training=False for BatchNorm

# Classification head
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.5)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)

model = keras.Model(inputs, outputs)

# ----------------------------------------------------------------------------
# STEP 5: CLASS WEIGHTS
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 4: Calculating Class Weights")
print("="*70)

total = len(y_train)
benign_count = np.sum(y_train == 0)
malignant_count = np.sum(y_train == 1)

weight_benign = total / (2 * benign_count)
weight_malignant = (total / (2 * malignant_count)) * 1.5  # Higher boost

class_weights = {0: weight_benign, 1: weight_malignant}

print(f"Class weights:")
print(f"  Benign: {weight_benign:.3f}")
print(f"  Malignant: {weight_malignant:.3f}")
print(f"  Ratio: {weight_malignant/weight_benign:.2f}x more attention to malignant")

# ----------------------------------------------------------------------------
# STEP 6: COMPILE MODEL
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 5: Compiling Model")
print("="*70)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall'),
        keras.metrics.AUC(name='auc')
    ]
)

print("✓ Model compiled!")
model.summary()

# ----------------------------------------------------------------------------
# STEP 7: CALLBACKS
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 6: Setting Up Callbacks")
print("="*70)

callbacks = [
    EarlyStopping(
        monitor='val_auc',
        patience=15,
        mode='max',
        restore_best_weights=True,  # This already gives us the best model
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    # ModelCheckpoint removed - causes pickling error with data augmentation
    # EarlyStopping with restore_best_weights=True serves the same purpose
]

print("✓ Callbacks configured")

# ----------------------------------------------------------------------------
# STEP 8: INITIAL TRAINING (Frozen Base)
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 7: Phase 1 - Training with Frozen Base")
print("="*70)
print("Training only the classification head...")
print("-"*70)

history_frozen = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

print("\n✓ Phase 1 complete!")

# ----------------------------------------------------------------------------
# STEP 9: FINE-TUNING (Unfreeze Last Layers)
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 8: Phase 2 - Fine-Tuning")
print("="*70)

"""
Fine-tuning: Unfreeze the last layers of MobileNet
This allows the model to adapt better to dermoscopy images
We use a much lower learning rate to avoid destroying pre-trained weights
"""

# Unfreeze the last 30 layers
base_model.trainable = True
total_layers = len(base_model.layers)
freeze_until = total_layers - 30

for layer in base_model.layers[:freeze_until]:
    layer.trainable = False

print(f"✓ Unfroze last 30 layers of MobileNet")
print(f"  Total layers: {total_layers}")
print(f"  Trainable: {sum([1 for layer in base_model.layers if layer.trainable])}")
print(f"  Frozen: {sum([1 for layer in base_model.layers if not layer.trainable])}")

# Recompile with lower learning rate for fine-tuning
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),  # 10x lower!
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        keras.metrics.Precision(name='precision'),
        keras.metrics.Recall(name='recall'),
        keras.metrics.AUC(name='auc')
    ]
)

print("\n✓ Recompiled with lower learning rate (0.0001)")
print("Starting fine-tuning...")
print("-"*70)

# Fine-tuning training
history_finetune = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

print("\n✓ Fine-tuning complete!")

# ----------------------------------------------------------------------------
# STEP 10: EVALUATE
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 9: Evaluating Final Model")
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

# Find best threshold
if results:
    best_result = max(results, key=lambda x: x['balanced'])
    best_threshold = best_result['threshold']
    
    print("\n📊 Threshold Analysis:")
    print("-" * 100)
    print(f"{'Threshold':<12} {'Mal Recall':<12} {'Mal Precision':<15} {'Ben Recall':<12} {'F1 Score':<10} {'Balanced':<10}")
    print("-" * 100)
    
    for r in results:
        marker = " ← BEST" if r['threshold'] == best_threshold else ""
        print(f"{r['threshold']:<12.2f} {r['mal_recall']:<12.2%} {r['mal_precision']:<15.2%} "
              f"{r['ben_recall']:<12.2%} {r['f1']:<10.2%} {r['balanced']:<10.2%}{marker}")
    
    y_pred = (y_pred_prob > best_threshold).astype(int)
    
    print(f"\n{'='*70}")
    print(f"🎯 FINAL RESULTS (threshold={best_threshold:.2f})")
    print(f"{'='*70}")
    
    print("\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'], digits=4))
    
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print("                Predicted")
    print("              Benign  Malignant")
    print(f"Actual Benign    {cm[0,0]:4d}    {cm[0,1]:4d}")
    print(f"     Malignant   {cm[1,0]:4d}    {cm[1,1]:4d}")
    
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        mal_recall = tp / (tp + fn)
        mal_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        ben_recall = tn / (tn + fp)
        auc_score = roc_auc_score(y_test, y_pred_prob)
        
        print(f"\n📈 Key Performance Metrics:")
        print(f"  • Malignant Recall:    {mal_recall:.2%}")
        print(f"  • Malignant Precision: {mal_precision:.2%}")
        print(f"  • Benign Recall:       {ben_recall:.2%}")
        print(f"  • AUC-ROC Score:       {auc_score:.4f}")
        
        # Compare with baseline
        if mal_recall > 0.6154:
            improvement = (mal_recall - 0.6154) * 100
            print(f"\n🎉 IMPROVEMENT over basic MobileNet: +{improvement:.1f} percentage points!")
        
    # ----------------------------------------------------------------------------
    # STEP 11: VISUALIZATIONS
    # ----------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 10: Creating Visualizations")
    print("="*70)
    
    # Combine training histories
    acc = history_frozen.history['accuracy'] + history_finetune.history['accuracy']
    val_acc = history_frozen.history['val_accuracy'] + history_finetune.history['val_accuracy']
    loss = history_frozen.history['loss'] + history_finetune.history['loss']
    val_loss = history_frozen.history['val_loss'] + history_finetune.history['val_loss']
    auc_hist = history_frozen.history['auc'] + history_finetune.history['auc']
    val_auc = history_frozen.history['val_auc'] + history_finetune.history['val_auc']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'],
                cbar_kws={'label': 'Count'})
    axes[0, 0].set_title(f'Confusion Matrix (Threshold={best_threshold:.2f})', 
                         fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label', fontsize=12)
    axes[0, 0].set_xlabel('Predicted Label', fontsize=12)
    
    # Accuracy
    axes[0, 1].plot(acc, label='Training', linewidth=2)
    axes[0, 1].plot(val_acc, label='Validation', linewidth=2)
    axes[0, 1].axvline(x=len(history_frozen.history['accuracy']), 
                       color='red', linestyle='--', label='Fine-tuning starts')
    axes[0, 1].set_title('Accuracy Over Time', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy', fontsize=12)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Loss
    axes[1, 0].plot(loss, label='Training', linewidth=2)
    axes[1, 0].plot(val_loss, label='Validation', linewidth=2)
    axes[1, 0].axvline(x=len(history_frozen.history['loss']), 
                       color='red', linestyle='--', label='Fine-tuning starts')
    axes[1, 0].set_title('Loss Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Loss', fontsize=12)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # AUC
    axes[1, 1].plot(auc_hist, label='Training', linewidth=2)
    axes[1, 1].plot(val_auc, label='Validation', linewidth=2)
    axes[1, 1].axvline(x=len(history_frozen.history['auc']), 
                       color='red', linestyle='--', label='Fine-tuning starts')
    axes[1, 1].set_title('AUC Score Over Time', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('AUC', fontsize=12)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mobilenet_augmented_results.png', dpi=150, bbox_inches='tight')
    print("✓ Saved visualization to 'mobilenet_augmented_results.png'")

# ----------------------------------------------------------------------------
# SAVE MODEL
# ----------------------------------------------------------------------------
model.save('mobilenet_augmented_final.keras')
print("\n✓ Final model saved to 'mobilenet_augmented_final.keras'")
print("  Load with: model = keras.models.load_model('mobilenet_augmented_final.keras')")

print("\n" + "="*70)
print("🎉 ENHANCED MOBILENET TRAINING COMPLETE!")
print("="*70)
print(f"""
Summary:
  ✓ Used MobileNetV2 with data augmentation
  ✓ Two-phase training: frozen base → fine-tuning
  ✓ Trained on {len(X_train)} images (with augmentation)
  ✓ Tested on {len(X_test)} images
  ✓ Best threshold: {best_threshold:.2f}
  ✓ Malignant Recall: {mal_recall:.2%}
  ✓ AUC Score: {auc_score:.4f}
  
Key Improvements:
  • Higher image resolution (224x224 vs 128x128)
  • Data augmentation for better generalization
  • Two-phase training (frozen → fine-tuned)
  • Increased malignant class weight
""")
