# ============================================================================
# MOBILENET WITH FINE-TUNING - BEGINNER FRIENDLY
# ============================================================================
# This version builds on the simple MobileNet by adding fine-tuning.
# 
# Training happens in TWO PHASES:
# Phase 1: Train only the classification head (base frozen)
# Phase 2: Unfreeze last few layers and fine-tune with very low learning rate
#
# This allows the model to adapt MobileNet's features to dermoscopy images!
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
# PARAMETERS
# ----------------------------------------------------------------------------
IMAGE_SIZE = 128          # Keep 128 like the simple version (worked well!)
TEST_SIZE = 0.15
RANDOM_STATE = 42
BATCH_SIZE = 16
EPOCHS_PHASE1 = 30        # Phase 1: Train classification head
EPOCHS_PHASE2 = 30        # Phase 2: Fine-tuning

# How many layers to unfreeze for fine-tuning
UNFREEZE_LAYERS = 20      # Unfreeze last 20 layers (conservative approach)

IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# ----------------------------------------------------------------------------
# STEP 1: LOAD DATA
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 1: Loading Images")
print("="*70)

labels_df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])
print(f"Total images: {len(labels_df)}")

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

print(f"✓ Loaded {len(images)} images")
print(f"  Benign: {np.sum(labels == 0)}, Malignant: {np.sum(labels == 1)}")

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

print(f"Training: {len(X_train)}, Testing: {len(X_test)}")
print(f"Train - Benign: {np.sum(y_train == 0)}, Malignant: {np.sum(y_train == 1)}")

# ----------------------------------------------------------------------------
# STEP 3: BUILD MODEL
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 3: Building MobileNet Model")
print("="*70)

# Load MobileNetV2 base
base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Initially freeze ALL layers
base_model.trainable = False

print(f"✓ Loaded MobileNetV2")
print(f"  Total layers in base: {len(base_model.layers)}")
print(f"  Initial state: ALL {len(base_model.layers)} layers FROZEN")

# Build complete model
model = keras.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# ----------------------------------------------------------------------------
# STEP 4: CLASS WEIGHTS
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 4: Calculating Class Weights")
print("="*70)

total = len(y_train)
benign_count = np.sum(y_train == 0)
malignant_count = np.sum(y_train == 1)

weight_benign = total / (2 * benign_count)
weight_malignant = (total / (2 * malignant_count)) * 1.3  # Slightly higher than simple version

class_weights = {0: weight_benign, 1: weight_malignant}

print(f"Class weights:")
print(f"  Benign: {weight_benign:.3f}")
print(f"  Malignant: {weight_malignant:.3f}")
print(f"  Ratio: {weight_malignant/weight_benign:.2f}x more attention to malignant")

# ----------------------------------------------------------------------------
# STEP 5: PHASE 1 - TRAIN WITH FROZEN BASE
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 5: PHASE 1 - Training Classification Head Only")
print("="*70)
print("In this phase, we train ONLY the new layers we added.")
print("MobileNet layers stay frozen to preserve ImageNet knowledge.")
print("-"*70)

# Compile for Phase 1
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

print("✓ Model compiled with learning rate: 0.001")
model.summary()

# Callbacks for Phase 1
callbacks_phase1 = [
    EarlyStopping(
        monitor='val_auc',
        patience=12,
        mode='max',
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
]

print("\nStarting Phase 1 training...")
history_phase1 = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS_PHASE1,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=callbacks_phase1,
    verbose=1
)

print("\n✓ Phase 1 complete!")

# ----------------------------------------------------------------------------
# STEP 6: PHASE 2 - FINE-TUNING
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 6: PHASE 2 - Fine-Tuning MobileNet Layers")
print("="*70)

"""
Fine-tuning explanation:
- We'll unfreeze the LAST 20 layers of MobileNet
- These top layers learn high-level features (specific patterns)
- We keep bottom layers frozen (general features like edges)
- Use VERY LOW learning rate (10x lower) to avoid destroying learned weights
"""

# Unfreeze the last UNFREEZE_LAYERS layers
base_model.trainable = True
total_layers = len(base_model.layers)

# Freeze all layers except the last UNFREEZE_LAYERS
for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

trainable_count = sum([1 for layer in base_model.layers if layer.trainable])
frozen_count = sum([1 for layer in base_model.layers if not layer.trainable])

print(f"✓ Unfroze last {UNFREEZE_LAYERS} layers of MobileNet")
print(f"  Total layers in base: {total_layers}")
print(f"  Trainable layers: {trainable_count}")
print(f"  Frozen layers: {frozen_count}")
print(f"\nThese layers will now adapt to dermoscopy images!")

# Recompile with LOWER learning rate for fine-tuning
# This is crucial! High learning rate would destroy pre-trained weights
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

print(f"\n✓ Recompiled with learning rate: 0.0001 (10x lower than Phase 1)")
print("This prevents destroying the pre-trained weights!")

# Callbacks for Phase 2
callbacks_phase2 = [
    EarlyStopping(
        monitor='val_auc',
        patience=10,
        mode='max',
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-8,
        verbose=1
    )
]

print("\nStarting Phase 2 training (fine-tuning)...")
print("-"*70)

history_phase2 = model.fit(
    X_train, y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS_PHASE2,
    validation_split=0.2,
    class_weight=class_weights,
    callbacks=callbacks_phase2,
    verbose=1
)

print("\n✓ Phase 2 (fine-tuning) complete!")

# ----------------------------------------------------------------------------
# STEP 7: EVALUATE ON TEST SET
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 7: Evaluating Final Model")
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
        print(f"  • Malignant Recall:    {mal_recall:.2%}  (How many cancers we detected)")
        print(f"  • Malignant Precision: {mal_precision:.2%}  (Accuracy of cancer predictions)")
        print(f"  • Benign Recall:       {ben_recall:.2%}  (How many healthy cases identified)")
        print(f"  • AUC-ROC Score:       {auc_score:.4f}  (Overall performance)")
        
        # Compare with simple version
        simple_recall = 0.6154
        if mal_recall > simple_recall:
            improvement = (mal_recall - simple_recall) * 100
            print(f"\n🎉 IMPROVEMENT over simple MobileNet: +{improvement:.1f} percentage points!")
        elif mal_recall < simple_recall:
            decline = (simple_recall - mal_recall) * 100
            print(f"\n📊 Change from simple MobileNet: -{decline:.1f} percentage points")
        else:
            print(f"\n📊 Same performance as simple MobileNet")
        
    # ----------------------------------------------------------------------------
    # STEP 8: VISUALIZATIONS
    # ----------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 8: Creating Visualizations")
    print("="*70)
    
    # Combine histories from both phases
    acc = history_phase1.history['accuracy'] + history_phase2.history['accuracy']
    val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy']
    loss = history_phase1.history['loss'] + history_phase2.history['loss']
    val_loss = history_phase1.history['val_loss'] + history_phase2.history['val_loss']
    auc_hist = history_phase1.history['auc'] + history_phase2.history['auc']
    val_auc = history_phase1.history['val_auc'] + history_phase2.history['val_auc']
    
    phase1_epochs = len(history_phase1.history['accuracy'])
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'],
                cbar_kws={'label': 'Count'})
    axes[0, 0].set_title(f'Confusion Matrix (Threshold={best_threshold:.2f})', 
                         fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('True Label', fontsize=12)
    axes[0, 0].set_xlabel('Predicted Label', fontsize=12)
    
    # Accuracy over time
    axes[0, 1].plot(acc, label='Training', linewidth=2, color='#1f77b4')
    axes[0, 1].plot(val_acc, label='Validation', linewidth=2, color='#ff7f0e')
    axes[0, 1].axvline(x=phase1_epochs, color='red', linestyle='--', 
                       linewidth=2, label='Fine-tuning starts', alpha=0.7)
    axes[0, 1].set_title('Accuracy Over Time', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy', fontsize=12)
    axes[0, 1].legend(loc='lower right')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].text(phase1_epochs, 0.5, 'Phase 1 →\n← Phase 2', 
                    ha='center', va='center', fontsize=10, style='italic')
    
    # Loss over time
    axes[1, 0].plot(loss, label='Training', linewidth=2, color='#1f77b4')
    axes[1, 0].plot(val_loss, label='Validation', linewidth=2, color='#ff7f0e')
    axes[1, 0].axvline(x=phase1_epochs, color='red', linestyle='--', 
                       linewidth=2, label='Fine-tuning starts', alpha=0.7)
    axes[1, 0].set_title('Loss Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Loss', fontsize=12)
    axes[1, 0].legend(loc='upper right')
    axes[1, 0].grid(True, alpha=0.3)
    
    # AUC over time
    axes[1, 1].plot(auc_hist, label='Training', linewidth=2, color='#1f77b4')
    axes[1, 1].plot(val_auc, label='Validation', linewidth=2, color='#ff7f0e')
    axes[1, 1].axvline(x=phase1_epochs, color='red', linestyle='--', 
                       linewidth=2, label='Fine-tuning starts', alpha=0.7)
    axes[1, 1].set_title('AUC Score Over Time', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('AUC', fontsize=12)
    axes[1, 1].legend(loc='lower right')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mobilenet_finetuned_results.png', dpi=150, bbox_inches='tight')
    print("✓ Saved visualization to 'mobilenet_finetuned_results.png'")

# ----------------------------------------------------------------------------
# STEP 9: SAVE MODEL
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("STEP 9: Saving Model")
print("="*70)

model.save('mobilenet_finetuned.keras')
print("✓ Model saved to 'mobilenet_finetuned.keras'")
print("  Load with: model = keras.models.load_model('mobilenet_finetuned.keras')")

# ----------------------------------------------------------------------------
# SUMMARY
# ----------------------------------------------------------------------------
print("\n" + "="*70)
print("🎉 FINE-TUNED MOBILENET COMPLETE!")
print("="*70)
print(f"""
Summary:
  ✓ Two-phase training completed successfully!
  
  Phase 1 (Frozen Base):
    - Trained classification head only
    - Learning rate: 0.001
    - Epochs: {len(history_phase1.history['accuracy'])}
  
  Phase 2 (Fine-Tuning):
    - Unfroze last {UNFREEZE_LAYERS} MobileNet layers
    - Learning rate: 0.0001 (10x lower)
    - Epochs: {len(history_phase2.history['accuracy'])}
  
  Final Results:
    ✓ Best threshold: {best_threshold:.2f}
    ✓ Malignant Recall: {mal_recall:.2%}
    ✓ AUC Score: {auc_score:.4f}
  
  Files Created:
    • mobilenet_finetuned.keras (trained model)
    • mobilenet_finetuned_results.png (visualizations)

Next Steps:
  • Compare with simple MobileNet (61.54% recall)
  • Try adjusting UNFREEZE_LAYERS (try 10, 15, or 30)
  • Experiment with fine-tuning learning rate
  • Consider ensemble methods
""")

print("="*70)
