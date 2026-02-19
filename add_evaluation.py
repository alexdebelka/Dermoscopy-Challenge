
import json

notebook_path = '/Users/alexdebelka/Downloads/provizoriu/dermoscopy_cnn_experiments.ipynb'

with open(notebook_path, 'r') as f:
    nb = json.load(f)

new_cells = []

def add_markdown(source):
    new_cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split("\n")]
    })

def add_code(source):
    new_cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split("\n")]
    })

# Data for new cells
add_markdown("""## 7. Detailed Performance Analysis
Let's dive deeper than just "Accuracy". We want to know:
- **True Positives**: Malignant cases correctly found.
- **False Negatives**: Malignant cases MISSED (Dangerous!).
""")

add_code("""# Get predictions from the best model (Transfer Learning)
print("Generating predictions...")
y_pred_probs = transfer_model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)

# 1. Classification Report
print("\\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Benign', 'Malignant'], 
            yticklabels=['Benign', 'Malignant'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()""")

add_markdown("""## 8. Visualizing Predictions
Let's look at the images themselves and see where the model was right or wrong.
- **Green Title**: Correct Prediction
- **Red Title**: Wrong Prediction
""")

add_code("""def visualize_predictions(model, images, true_labels, num_samples=10):
    # Prepare figure
    plt.figure(figsize=(15, 6))
    
    # Randomly select samples
    indices = np.random.choice(len(images), num_samples, replace=False)
    
    for i, idx in enumerate(indices):
        img = images[idx]
        true_label = true_labels[idx]
        
        # Predict
        # Expand dims because model expects a batch (1, 128, 128, 3)
        prob = model.predict(np.expand_dims(img, axis=0), verbose=0)[0][0]
        pred_label = 1 if prob > 0.5 else 0
        
        # Determine color
        is_correct = (pred_label == true_label)
        color = 'green' if is_correct else 'red'
        
        label_map = {0: 'Benign', 1: 'Malignant'}
        
        plt.subplot(2, 5, i + 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"True: {label_map[true_label]}\\nPred: {label_map[pred_label]}\\n({prob:.2f})", 
                  color=color, fontsize=10)
        
    plt.tight_layout()
    plt.show()

print("Visualizing Transfer Model Predictions on Test Set:")
visualize_predictions(transfer_model, X_test, y_test)""")

# Append new cells to the notebook
nb['cells'].extend(new_cells)

with open(notebook_path, 'w') as f:
    json.dump(nb, f, indent=2)

print("Added detailed evaluation section to notebook.")
