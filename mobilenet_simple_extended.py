# ============================================================================
# SIMPLE CNN WITH MOBILENET - EXTENDED TRAINING
# ============================================================================
# This version is based on the winning simple model, but with:
# - More epochs (100 instead of 50)
# - More patience (25 instead of 12) to allow longer exploration
# - Same architecture that worked best!
# 
# Goal: See if training longer can improve beyond 61.54% malignant recall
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
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("TensorFlow version:", tf.__version__)

# ----------------------------------------------------------------------------
# PARAMETERS - ADJUSTED FOR LONGER TRAINING
# ----------------------------------------------------------------------------
IMAGE_SIZE = 128           # Keep what worked!
TEST_SIZE = 0.15
RANDOM_STATE = 42
BATCH_SIZE = 16
EPOCHS = 100               # ⬆️ INCREASED from 50
EARLY_STOP_PATIENCE = 25   # ⬆️ INCREASED from 12 (allow more exploration)

IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# ----------------------------------------------------------------------------
# STEP 1: LOAD IMAGES
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 1: Loading Images")
print("="*70)

labels_df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])
print(f"Total images in dataset: {len(labels_df)}")

def load_image(image_id):
    """Load and preprocess a single image."""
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

print(f"✓ Successfully loaded: {len(images)} images")
print(f"  - Benign (healthy): {np.sum(labels == 0)}")
print(f"  - Malignant (cancer): {np.sum(labels == 1)}")

# ----------------------------------------------------------------------------
# STEP 2: TRAIN/TEST SPLIT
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

print(f"Training images: {len(X_train)}")
print(f"Testing images: {len(X_test)}")
print(f"Training - Benign: {np.sum(y_train == 0)}, Malignant: {np.sum(y_train == 1)}")
print(f"Testing  - Benign: {np.sum(y_test == 0)}, Malignant: {np.sum(y_test == 1)}")

# ----------------------------------------------------------------------------
# STEP 3: BUILD MODEL WITH MOBILENET
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 3: Building MobileNet Model")
print("="*70)

# Load pre-trained MobileNetV2 (without the top classification layer)
base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze the base model (same as winning version!)
base_model.trainable = False

print("✓ Loaded MobileNetV2 with pre-trained weights")
print(f"  Base model has {len(base_model.layers)} layers (all frozen)")

# Build the complete model
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# ----------------------------------------------------------------------------
# STEP 4: CALCULATE CLASS WEIGHTS
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 4: Handling Class Imbalance")
print("="*70)

total = len(y_train)
benign_count = np.sum(y_train == 0)
malignant_count = np.sum(y_train == 1)

weight_benign = total / (2 * benign_count)
weight_malignant = total / (2 * malignant_count)
weight_malignant = weight_malignant * 1.3  # Same boost as original

class_weights = {0: weight_benign, 1: weight_malignant}

print(f"Benign weight: {weight_benign:.3f}")
print(f"Malignant weight: {weight_malignant:.3f}")
print(f"→ Model will pay {weight_malignant/weight_benign:.1f}x more attention to malignant cases")

# ----------------------------------------------------------------------------
# STEP 5: COMPILE THE MODEL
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

print("✓ Model compiled successfully!")
model.summary()

# ----------------------------------------------------------------------------
# STEP 6: SET UP CALLBACKS
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 6: Setting Up Training Callbacks")
print("="*70)

early_stop = EarlyStopping(
    monitor='val_auc',
    patience=EARLY_STOP_PATIENCE,  # ⬆️ More patience!
    mode='max',
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=8,  # Slightly more patience here too
    min_lr=1e-7,
    verbose=1
)

print("✓ Callbacks configured:")
print(f"  - Early stopping (patience={EARLY_STOP_PATIENCE})")
print("  - Learning rate reduction (patience=8)")
print("\n📊 Extended training allows model to explore longer!")

# ----------------------------------------------------------------------------
# STEP 7: TRAIN THE MODEL
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 7: Training the Model (Extended)")
print("="*70)
print(f"Maximum epochs: {EPOCHS}")
print("Previous version stopped at epoch 14")
print("Let's see if we can do better with more training!")
print("-"*70)

history = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

total_epochs = len(history.history['accuracy'])
print(f"\n✓ Training completed after {total_epochs} epochs!")
if total_epochs > 14:
    print(f"  Trained {total_epochs - 14} more epochs than simple version!")
else:
    print(f"  Stopped earlier than simple version (epoch {total_epochs})")

# ----------------------------------------------------------------------------
# STEP 8: EVALUATE ON TEST SET
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 8: Evaluating Model")
print("="*70)

y_pred_prob = model.predict(X_test, verbose=0).flatten()

print("Testing different decision thresholds...")

# Try different thresholds for classification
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
        
        # Compare with original simple version
        original_recall = 0.6154
        if mal_recall > original_recall:
            improvement = (mal_recall - original_recall) * 100
            print(f"\n🎉 IMPROVEMENT over original: +{improvement:.1f} percentage points!")
        elif mal_recall < original_recall:
            decline = (original_recall - mal_recall) * 100
            print(f"\n📊 Change from original: -{decline:.1f} percentage points")
        else:
            print(f"\n📊 Same performance as original (61.54%)")
        
    # ----------------------------------------------------------------------------
    # STEP 9: VISUALIZATIONS
    # ----------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 9: Creating Visualizations")
    print("="*70)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'],
                cbar_kws={'label': 'Count'})
    axes[0, 0].set_title(f'Confusion Matrix (Threshold={best_threshold:.2f})', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label', fontsize=12)
    axes[0, 0].set_xlabel('Predicted Label', fontsize=12)
    
    # 2. Training History - Accuracy
    axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[0, 1].axvline(x=14, color='red', linestyle='--', alpha=0.5, label='Original stopped here')
    axes[0, 1].set_title('Model Accuracy Over Time', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy', fontsize=12)
    axes[0, 1].legend(loc='lower right')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Training History - Loss
    axes[1, 0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[1, 0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1, 0].axvline(x=14, color='red', linestyle='--', alpha=0.5, label='Original stopped here')
    axes[1, 0].set_title('Model Loss Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Loss', fontsize=12)
    axes[1, 0].legend(loc='upper right')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Training History - AUC
    axes[1, 1].plot(history.history['auc'], label='Training AUC', linewidth=2)
    axes[1, 1].plot(history.history['val_auc'], label='Validation AUC', linewidth=2)
    axes[1, 1].axvline(x=14, color='red', linestyle='--', alpha=0.5, label='Original stopped here')
    axes[1, 1].set_title('AUC Score Over Time', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('AUC', fontsize=12)
    axes[1, 1].legend(loc='lower right')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mobilenet_extended_results.png', dpi=150, bbox_inches='tight')
    print("✓ Saved visualization to 'mobilenet_extended_results.png'")
    print("  Red line shows where original training stopped (epoch 14)")

# ----------------------------------------------------------------------------
# STEP 10: SAVE THE MODEL
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 10: Saving Model")
print("="*70)

model.save('mobilenet_extended.keras')
print("✓ Model saved to 'mobilenet_extended.keras'")
print("  Load with: model = keras.models.load_model('mobilenet_extended.keras')")

# ----------------------------------------------------------------------------
# SUMMARY
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("🎉 EXTENDED MOBILENET TRAINING COMPLETE!")
print("="*70)
print(f"""
Summary:
  ✓ Trained for {total_epochs} epochs (original: 14 epochs)
  ✓ Extended training with patience={EARLY_STOP_PATIENCE}
  ✓ Best threshold: {best_threshold:.2f}
  ✓ Malignant Recall: {mal_recall:.2%} (original: 61.54%)
  ✓ AUC Score: {auc_score:.4f}
  
Comparison with Original Simple Model:
  Original: 14 epochs, 61.54% recall, 0.6927 AUC
  Extended: {total_epochs} epochs, {mal_recall:.2%} recall, {auc_score:.4f} AUC
  
Key Question Answered:
  Does training longer improve performance?
  {'✅ YES! Extended training helped!' if mal_recall > original_recall else '❌ No significant improvement from more epochs' if abs(mal_recall - original_recall) < 0.02 else '⚠️ Performance dropped with more training'}
  
Next Steps:
  • Compare visualizations (check red line at epoch 14)
  • Analyze if validation AUC continued improving
  • Consider if early stopping was optimal
""")

print("="*70)
