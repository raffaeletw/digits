import torch
from src.model import SimpleCNN

# 1. Create a dummy image batch (Batch Size 1, RGB, 64x64)
dummy_input = torch.randn(1, 3, 64, 64)

# 2. Instantiate model
model = SimpleCNN()

# 3. Pass input through
output = model(dummy_input)

# 4. Check logic
print(f"Input Shape: {dummy_input.shape}")
print(f"Output Shape: {output.shape}")
# Expected: torch.Size([1, 10])