import os
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image


class SignLanguageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples = []
        self._init_dataset()

    def _init_dataset(self):
        # 1. Get all folder names
        folder_names = [d.name for d in self.root_dir.iterdir() if d.is_dir()]

        # 2. CRITICAL FIX: Sort them numerically!
        # If we don't do this, '10' might come before '2', or '9' before '0'.
        folder_names.sort(key=lambda x: int(x) if x.isdigit() else x)

        # Debugging: Verify the order in the console
        print(f"Class Mapping for {self.root_dir}: {folder_names}")

        for label_index, folder_name in enumerate(folder_names):
            class_dir = self.root_dir / folder_name

            # Scan for images
            for img_path in class_dir.glob('*'):
                if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
                    # We store the integer label (0, 1, 2...)
                    self.samples.append((img_path, label_index))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        try:
            # Force Grayscale ('L') to match your new dataset
            image = Image.open(img_path).convert('L')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            raise e

        if self.transform:
            image = self.transform(image)

        return image, label