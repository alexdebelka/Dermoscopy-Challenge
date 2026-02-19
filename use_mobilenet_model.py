# ============================================================================
# USE MOBILENET MODEL - PREDICTION SCRIPT
# ============================================================================
# This script loads the trained MobileNet model and makes predictions
# on dermoscopy images.
#
# Best Model: mobilenet_extended.keras
# Performance: 65.38% malignant recall, 0.7728 AUC
# Optimal Threshold: 0.65
# ============================================================================

import os
import cv2
import numpy as np
import pandas as pd
from tensorflow import keras

print("="*70)
print("🔬 DERMOSCOPY IMAGE CLASSIFIER")
print("="*70)
print("Model: MobileNet Extended (65.38% malignant recall)")
print("="*70)

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
MODEL_PATH = 'mobilenet_extended.keras'
IMAGE_SIZE = 128
THRESHOLD = 0.65  # Optimal threshold for balanced performance

# Threshold options (you can change this based on your needs):
# - 0.50: More aggressive (76.92% recall, more false alarms)
# - 0.65: Balanced (65.38% recall, fewer false alarms) ← RECOMMENDED
# - 0.70: Conservative (46.15% recall, very few false alarms)

# ----------------------------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------------------------
print("\n📦 Loading trained model...")
try:
    model = keras.models.load_model(MODEL_PATH)
    print(f"✓ Model loaded successfully from '{MODEL_PATH}'")
    print(f"✓ Using threshold: {THRESHOLD}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print(f"\n💡 Make sure '{MODEL_PATH}' exists!")
    print("   Run 'python mobilenet_simple_extended.py' first to train the model.")
    exit(1)

# ----------------------------------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------------------------------

def preprocess_image(image_path):
    """
    Preprocess a single image for prediction.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        Preprocessed image ready for model input
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Convert BGR (OpenCV) to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to model input size
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    
    # Normalize to 0-1 range
    img = img.astype(np.float32) / 255.0
    
    return img


def predict_single_image(image_path, threshold=THRESHOLD):
    """
    Predict whether an image is benign or malignant.
    
    Args:
        image_path: Path to the dermoscopy image
        threshold: Decision threshold (default: 0.65)
        
    Returns:
        Dictionary with prediction results
    """
    # Preprocess image
    img = preprocess_image(image_path)
    
    # Add batch dimension
    img_array = np.expand_dims(img, axis=0)
    
    # Get prediction probability
    probability = model.predict(img_array, verbose=0)[0][0]
    
    # Make binary prediction
    prediction = "Malignant" if probability > threshold else "Benign"
    confidence = probability if probability > threshold else (1 - probability)
    
    return {
        'image_path': image_path,
        'prediction': prediction,
        'probability': probability,
        'confidence': confidence,
        'threshold': threshold
    }


def predict_batch(image_paths, threshold=THRESHOLD):
    """
    Predict multiple images at once.
    
    Args:
        image_paths: List of image paths
        threshold: Decision threshold
        
    Returns:
        List of prediction dictionaries
    """
    results = []
    
    print(f"\n🔍 Processing {len(image_paths)} images...")
    for i, image_path in enumerate(image_paths, 1):
        try:
            result = predict_single_image(image_path, threshold)
            results.append(result)
            
            # Print progress
            pred = result['prediction']
            prob = result['probability']
            icon = "🔴" if pred == "Malignant" else "🟢"
            print(f"  [{i}/{len(image_paths)}] {icon} {pred} ({prob:.2%}) - {os.path.basename(image_path)}")
            
        except Exception as e:
            print(f"  ❌ Error processing {image_path}: {e}")
            results.append({
                'image_path': image_path,
                'prediction': 'ERROR',
                'probability': None,
                'confidence': None,
                'threshold': threshold,
                'error': str(e)
            })
    
    return results


def save_predictions_to_csv(results, output_path='predictions.csv'):
    """
    Save prediction results to a CSV file.
    
    Args:
        results: List of prediction dictionaries
        output_path: Path to save CSV file
    """
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"\n💾 Saved predictions to '{output_path}'")


# ----------------------------------------------------------------------------
# EXAMPLE USAGE
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("📋 USAGE EXAMPLES")
    print("="*70)
    
    # Example 1: Predict a single image
    print("\n--- Example 1: Single Image Prediction ---")
    print("Code:")
    print("  result = predict_single_image('images/ISIC_0000042.jpg')")
    print("  print(result)")
    
    # Example 2: Predict multiple images from a directory
    print("\n--- Example 2: Batch Prediction ---")
    print("Code:")
    print("  # Get all images from a directory")
    print("  image_dir = 'images'")
    print("  image_files = [os.path.join(image_dir, f)")
    print("                 for f in os.listdir(image_dir)")
    print("                 if f.endswith('.jpg')]")
    print("  ")
    print("  # Predict all images")
    print("  results = predict_batch(image_files[:10])  # First 10 images")
    print("  ")
    print("  # Save to CSV")
    print("  save_predictions_to_csv(results, 'my_predictions.csv')")
    
    # Example 3: Different thresholds
    print("\n--- Example 3: Using Different Thresholds ---")
    print("Code:")
    print("  # More aggressive (catch more cancers)")
    print("  result_aggressive = predict_single_image('test.jpg', threshold=0.50)")
    print("  ")
    print("  # Balanced (recommended)")
    print("  result_balanced = predict_single_image('test.jpg', threshold=0.65)")
    print("  ")
    print("  # Conservative (fewer false alarms)")
    print("  result_conservative = predict_single_image('test.jpg', threshold=0.70)")
    
    # Interactive demo
    print("\n" + "="*70)
    print("🚀 INTERACTIVE DEMO")
    print("="*70)
    
    IMAGE_DIR = 'images'
    
    if os.path.exists(IMAGE_DIR):
        # Get a few sample images
        sample_images = [os.path.join(IMAGE_DIR, f) 
                        for f in os.listdir(IMAGE_DIR) 
                        if f.endswith('.jpg')][:5]  # First 5 images
        
        if sample_images:
            print(f"\nTesting on {len(sample_images)} sample images from '{IMAGE_DIR}':")
            results = predict_batch(sample_images, threshold=THRESHOLD)
            
            # Summary statistics
            malignant_count = sum(1 for r in results if r.get('prediction') == 'Malignant')
            benign_count = sum(1 for r in results if r.get('prediction') == 'Benign')
            
            print(f"\n📊 Summary:")
            print(f"  Total images: {len(results)}")
            print(f"  Predicted Malignant: {malignant_count}")
            print(f"  Predicted Benign: {benign_count}")
            
            # Save results
            save_predictions_to_csv(results, 'demo_predictions.csv')
        else:
            print(f"\n⚠️  No .jpg images found in '{IMAGE_DIR}'")
    else:
        print(f"\n⚠️  Directory '{IMAGE_DIR}' not found")
        print("\n💡 To use this script:")
        print("   1. Make sure your images are in a folder")
        print("   2. Edit the IMAGE_DIR variable above")
        print("   3. Run the script again")
    
    print("\n" + "="*70)
    print("✅ READY TO USE!")
    print("="*70)
    print("\nYou can now modify this script to:")
    print("  • Change the threshold (line 20)")
    print("  • Process your own images")
    print("  • Integrate into your workflow")
    print("  • Build a web app or API")
    
    print("\n🎯 Quick Reference:")
    print("  • Model: mobilenet_extended.keras")
    print(f"  • Threshold: {THRESHOLD} (balanced)")
    print("  • Malignant recall: 65.38%")
    print("  • AUC: 0.7728")
    
    print("\n💡 Threshold Guidelines:")
    print("  • 0.50: High sensitivity (catch more cancers, more false alarms)")
    print("  • 0.65: Balanced (recommended for general use)")
    print("  • 0.70: High specificity (fewer false alarms, might miss some cancers)")
    
    print("="*70)
