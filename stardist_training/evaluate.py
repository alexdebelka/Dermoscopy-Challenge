"""
Quick evaluation script - loads saved model and evaluates on validation set.
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.io import imread
from skimage.transform import resize
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

from stardist.models import StarDist2D
from stardist.matching import matching_dataset
from csbdeep.utils import normalize

# Configuration
IMAGE_DIR = '/Users/alexdebelka/Downloads/provizoriu/images'
MASK_DIR = '/Users/alexdebelka/Downloads/masks 2'
LABELS_FILE = '/Users/alexdebelka/Downloads/provizoriu/Training_GroundTruth.csv'
MODEL_DIR = 'stardist_model'
MODEL_NAME = 'skin_lesion_stardist'
IMAGE_SIZE = (256, 256)

print("Loading saved model...")
model = StarDist2D(None, name=MODEL_NAME, basedir=MODEL_DIR)

print("Loading validation data...")
df = pd.read_csv(LABELS_FILE, header=None, names=['image_id', 'label'])

images, masks, labels = [], [], []
for _, row in tqdm(df.iterrows(), total=len(df)):
    img_path = os.path.join(IMAGE_DIR, f"{row['image_id']}.jpg")
    mask_path = os.path.join(MASK_DIR, f"{row['image_id']}_Segmentation.png")
    if not os.path.exists(img_path) or not os.path.exists(mask_path):
        continue
    img = imread(img_path)
    if img.ndim == 2: img = np.stack([img]*3, axis=-1)
    elif img.shape[-1] == 4: img = img[..., :3]
    mask = imread(mask_path)
    img = resize(img, IMAGE_SIZE, preserve_range=True).astype(np.uint8)
    mask = resize(mask, IMAGE_SIZE, preserve_range=True, order=0).astype(np.uint16)
    img = normalize(img, 1, 99.8, axis=(0, 1))
    images.append(img)
    masks.append(mask)
    labels.append(1 if row['label'] == 'malignant' else 0)

X, Y, labels = np.array(images), np.array(masks), np.array(labels)

# Same split as training (random_state=42 ensures same split)
_, X_val, _, Y_val = train_test_split(X, Y, test_size=0.1, stratify=labels, random_state=42)

print(f"\nEvaluating on {len(X_val)} validation samples...")
Y_pred = [model.predict_instances(img)[0] for img in tqdm(X_val)]

Y_val_list = [y.astype(np.int32) for y in Y_val]
stats = matching_dataset(Y_val_list, Y_pred, thresh=0.5, show_progress=False)

print("\n" + "=" * 50)
print("📊 VALIDATION METRICS (No Data Leakage)")
print("=" * 50)
print(f"  Precision:        {stats.precision:.4f}")
print(f"  Recall:           {stats.recall:.4f}")
print(f"  F1 Score:         {stats.f1:.4f}")
print(f"  Panoptic Quality: {stats.panoptic_quality:.4f}")
print(f"  Accuracy:         {stats.accuracy:.4f}")
print("=" * 50)

# Visualize
fig, axes = plt.subplots(4, 3, figsize=(12, 16))
for i in range(4):
    idx = np.random.randint(len(X_val))
    axes[i, 0].imshow(X_val[idx]); axes[i, 0].set_title("Input"); axes[i, 0].axis('off')
    axes[i, 1].imshow(Y_val[idx], cmap='viridis'); axes[i, 1].set_title("Ground Truth"); axes[i, 1].axis('off')
    axes[i, 2].imshow(Y_pred[idx], cmap='viridis'); axes[i, 2].set_title("Prediction"); axes[i, 2].axis('off')
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, 'predictions.png'), dpi=150)
print(f"\nSaved visualization to {MODEL_DIR}/predictions.png")
