import matplotlib.pyplot as plt
from src.data import SignLanguageDataset
import os

# Adjust path if needed
TRAIN_DIR = "data/raw/train"

# Load dataset
ds = SignLanguageDataset(TRAIN_DIR)

# Dictionary to map index to class name
# (Assuming your classes are folders "0", "1", etc.)
idx_to_class = {v: k for k, v in enumerate(os.listdir(TRAIN_DIR))}
# Note: The above line is dangerous if os.listdir is not sorted!
# This is likely where the bug is.

print("Class mapping based on os.listdir (Might be wrong!):")
print(idx_to_class)

# Show 5 random samples
fig, axes = plt.subplots(1, 5, figsize=(15, 3))
for i in range(5):
    # Pick a random index
    idx = i * 10
    img, label = ds[idx]

    # Show image
    axes[i].imshow(img)
    axes[i].set_title(f"Label: {label}")
    axes[i].axis('off')

plt.show()