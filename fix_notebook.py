
import json

notebook_path = '/Users/alexdebelka/Downloads/provizoriu/dermoscopy_cnn_experiments.ipynb'

with open(notebook_path, 'r') as f:
    nb = json.load(f)

count = 0
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        # Reconstruct the source string
        source_lines = cell['source']
        source_text = "".join(source_lines)
        
        if "metrics=['accuracy', 'AUC']" in source_text:
            new_source_text = source_text.replace(
                "metrics=['accuracy', 'AUC']", 
                "metrics=['accuracy', keras.metrics.AUC(name='auc')]"
            )
            
            # Convert back to list of lines, preserving approximate structure
            # splitlines(keepends=True) is best for this
            cell['source'] = new_source_text.splitlines(keepends=True)
            count += 1

print(f"Patched {count} occurrences.")

with open(notebook_path, 'w') as f:
    json.dump(nb, f, indent=2)
