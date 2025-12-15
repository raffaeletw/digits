import os
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image


class SignLanguageDataset(Dataset):
    """
    A custom dataset loader for Sign Language Digits.
    It expects a root directory with subfolders '0' through '9'.
    """

    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir (str): Path to the 'raw' folder containing subfolders 0-9.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []  # Will store tuples: (image_path, label)

        self._init_dataset()

    def _init_dataset(self):
        # We iterate 0-9 to ensure we only pick up the digit folders
        # and assign the correct integer label.
        for label in range(10):
            class_dir = self.root_dir / str(label)

            if not class_dir.exists():
                print(f"Warning: Directory {class_dir} not found.")
                continue

            # Scan for images (ignoring hidden files like .DS_Store)
            for img_path in class_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                    self.samples.append((img_path, label))

        print(f"Loaded {len(self.samples)} images from {self.root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        try:
            # .convert('RGB') is crucial! Some images might be RGBA or Grayscale,
            # which breaks the CNN dimensions if not standardized.
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # In production, you might return a dummy image or skip,
            # but here we crash to alert you of bad data.
            raise e

        if self.transform:
            image = self.transform(image)

        return image, label