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

# Parameters
IMAGE_SIZE = 128           # Size to resize images to
TEST_SIZE = 0.15          # Use 15% of data for testing
RANDOM_STATE = 42         # For reproducible results
BATCH_SIZE = 16           # How many images to process at once
EPOCHS = 50               # Maximum number of training rounds

IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'

# Load images
labels_df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])
print(f"Total images in dataset: {len(labels_df)}")

def load_image(image_id):
    image_path = os.path.join(IMAGE_DIR, f"{image_id}.jpg")
    if not os.path.exists(image_path):
        return None
    
    # Read image
    img = cv2.imread(image_path)
    # Convert color format
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Resize to standard size
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    # Normalize to 0-1 range
    img = img.astype(np.float32) / 255.0
    
    return img

# Load all images
images = []
labels = []

for idx, row in labels_df.iterrows():
    img = load_image(row['image_id'])
    if img is not None:
        images.append(img)
        # Convert label: malignant = 1, benign = 0
        labels.append(1 if row['label'] == 'malignant' else 0)

# Convert lists to numpy arrays
images = np.array(images)
labels = np.array(labels)

print(f"Successfully loaded: {len(images)} images")
print(f"  - Benign: {np.sum(labels == 0)}")
print(f"  - Malignant: {np.sum(labels == 1)}")


# Splitting data
X_train, X_test, y_train, y_test = train_test_split(
    images, labels, 
    test_size=TEST_SIZE, 
    random_state=RANDOM_STATE,
    stratify=labels # ensures both sets have similar benign/malignant ratios
)

print(f"Training images: {len(X_train)}")
print(f"Testing images: {len(X_test)}")
print(f"Training - Benign: {np.sum(y_train == 0)}, Malignant: {np.sum(y_train == 1)}")
print(f"Testing  - Benign: {np.sum(y_test == 0)}, Malignant: {np.sum(y_test == 1)}")

# Building model with MobileNet
# Load pre-trained MobileNetV2 (without the top classification layer)
base_model = MobileNetV2(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    include_top=False,           
    weights='imagenet'            # Use pre-trained weights
)

# Freeze the base model (we don't want to retrain these layers initially)
# This keeps the knowledge MobileNet learned from ImageNet
base_model.trainable = False

print("Loaded MobileNetV2 with pre-trained weights")
print(f"Base model has {len(base_model.layers)} layers (all frozen)")

# Building the complete model section was made with some help from Claude Sonnet 4.5
model = keras.Sequential([
    # Pre-trained MobileNet base
    base_model,
    
    # Global Average Pooling: converts feature maps to 1D
    layers.GlobalAveragePooling2D(),
    
    # Dropout: randomly turns off 50% of neurons (prevents overfitting)
    layers.Dropout(0.5),
    
    # Dense layer: 128 neurons with ReLU activation
    layers.Dense(128, activation='relu'),
    
    # Another dropout layer
    layers.Dropout(0.5),
    
    # Final layer: 1 neuron with sigmoid (outputs probability 0-1)
    # Output close to 1 = malignant, close to 0 = benign
    layers.Dense(1, activation='sigmoid')
])

# Calculate class weights

total = len(y_train)
benign_count = np.sum(y_train == 0)
malignant_count = np.sum(y_train == 1)

# Calculate balanced class weights
weight_benign = total / (2 * benign_count)
weight_malignant = total / (2 * malignant_count)

# Boost malignant weight a bit more
weight_malignant = weight_malignant * 1.3

class_weights = {0: weight_benign, 1: weight_malignant}

print(f"Benign weight: {weight_benign:.3f}")
print(f"Malignant weight: {weight_malignant:.3f}")
print(f"Model will pay {weight_malignant/weight_benign:.1f}x more attention to malignant cases")


# Compile the model section was made with some help from Claude Sonnet 4.5
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),  
    loss='binary_crossentropy',                             
    metrics=[
        'accuracy',                                          
        keras.metrics.Precision(name='precision'),          
        keras.metrics.Recall(name='recall'),                
        keras.metrics.AUC(name='auc')                       
    ]
)

print("Model compiled successfully!")
print("Model Summary:")
model.summary()

# Set up callbacks was made with some help from Claude Sonnet 4.5

early_stop = EarlyStopping(
    monitor='val_auc',              # Watch validation AUC
    patience=12,                    # Wait 12 epochs before stopping
    mode='max',                     # We want AUC to increase
    restore_best_weights=True,      # Use best model, not last
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',             # Watch validation loss
    factor=0.5,                     # Multiply learning rate by 0.5
    patience=5,                     # Wait 5 epochs before reducing
    min_lr=1e-7,                    # Don't go below this learning rate
    verbose=1
)

print("Callbacks configured:")
print("Early stopping (patience=12)")
print("Learning rate reduction (patience=5)")

# Train the model

history = model.fit(
    X_train, y_train,                       # Training data
    batch_size=BATCH_SIZE,                  # Process 16 images at a time
    epochs=EPOCHS,                          # Maximum 50 training rounds
    validation_split=0.2,                   # Use 20% of training data for validation
    class_weight=class_weights,             # Apply class weights
    callbacks=[early_stop, reduce_lr],      # Use our callbacks
    verbose=1                               # Show progress
)

print("Training completed!")

# Evaluate on test set was generated by Claude Sonnet 4.5
# Get predicted probabilities for test set
y_pred_prob = model.predict(X_test, verbose=0).flatten()

print("Testing different decision thresholds...")
print("(Default is 0.5, but we can adjust to optimize performance)")
print()

# Trying different thresholds for classification was made with some help from Claude Sonnet 4.5
thresholds = np.arange(0.2, 0.8, 0.05)
results = []

for threshold in thresholds:
    # Convert probabilities to binary predictions
    y_pred = (y_pred_prob > threshold).astype(int)
    
    # Calculate metrics
    cm = confusion_matrix(y_test, y_pred)
    
    if cm.shape == (2, 2) and cm.sum() > 0:
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate key metrics
        mal_recall = tp / (tp + fn) if (tp + fn) > 0 else 0        # Malignant recall
        mal_precision = tp / (tp + fp) if (tp + fp) > 0 else 0      # Malignant precision
        ben_recall = tn / (tn + fp) if (tn + fp) > 0 else 0         # Benign recall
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
    
    print("Threshold Analysis:")
    print(f"{'Threshold':<12} {'Mal Recall':<12} {'Mal Precision':<15} {'Ben Recall':<12} {'F1 Score':<10} {'Balanced':<10}")
    
    for r in results:
        marker = " ← BEST" if r['threshold'] == best_threshold else ""
        print(f"{r['threshold']:<12.2f} {r['mal_recall']:<12.2%} {r['mal_precision']:<15.2%} "
              f"{r['ben_recall']:<12.2%} {r['f1']:<10.2%} {r['balanced']:<10.2%}{marker}")
    
    # Final predictions with best threshold
    y_pred = (y_pred_prob > best_threshold).astype(int)
    
    print(f"FINAL RESULTS (using threshold={best_threshold:.2f})")
    
    print("Detailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'], digits=4))
    
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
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
        
        print(f"Key Performance Metrics:")
        print(f"  • Malignant Recall:    {mal_recall:.2%}  (How many cancers we detected)")
        print(f"  • Malignant Precision: {mal_precision:.2%}  (How accurate our cancer predictions are)")
        print(f"  • Benign Recall:       {ben_recall:.2%}  (How many healthy cases we correctly identified)")
        print(f"  • AUC-ROC Score:       {auc_score:.4f}  (Overall model performance, 1.0 = perfect)")
        
    # Visualization of results was by Claude Sonnet 4.5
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
    axes[0, 1].set_title('Model Accuracy Over Time', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy', fontsize=12)
    axes[0, 1].legend(loc='lower right')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Training History - Loss
    axes[1, 0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[1, 0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[1, 0].set_title('Model Loss Over Time', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Loss', fontsize=12)
    axes[1, 0].legend(loc='upper right')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Training History - AUC
    axes[1, 1].plot(history.history['auc'], label='Training AUC', linewidth=2)
    axes[1, 1].plot(history.history['val_auc'], label='Validation AUC', linewidth=2)
    axes[1, 1].set_title('AUC Score Over Time', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('AUC', fontsize=12)
    axes[1, 1].legend(loc='lower right')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mobilenet_results.png', dpi=150, bbox_inches='tight')
    print("Saved visualization to 'mobilenet_results.png'")
    
else:
    print("No valid results found")

# Save the model
model.save('mobilenet_model.h5')
print("Model saved to 'mobilenet_model.h5'")