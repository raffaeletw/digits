import argparse
import os  # <--- ADDED THIS (Critical for saving)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

# Import our custom modules
from src.data import SignLanguageDataset
from src.model import SimpleCNN


def get_args():
    parser = argparse.ArgumentParser(description="Train the Sign Language Recognizer")
    parser.add_argument('--epochs', type=int, default=10, help='Number of loops through the dataset')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate (step size)')
    parser.add_argument('--batch_size', type=int, default=32, help='Number of images processed at once')
    parser.add_argument('--data_dir', type=str, default='data/raw', help='Path to dataset')
    parser.add_argument('--save_path', type=str, default='models/best_model.pth', help='Where to save the result')
    return parser.parse_args()


def train(args):
    # 1. Device Config
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple MPS (Metal Performance Shaders) acceleration.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA GPU.")
    else:
        device = torch.device("cpu")
        print("Using CPU. (Warning: This might be slow)")

    # 2. Data Preparation
    # We apply robust transforms to EVERYTHING.
    # This teaches the model to handle rotation and bad lighting.
    data_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(15),  # Handle crooked hands
        transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Handle webcam lighting
        transforms.RandomResizedCrop(64, scale=(0.9, 1.0)),  # Slight zoom variance
        transforms.ToTensor(),
    ])

    # Load the dataset with these transforms
    full_dataset = SignLanguageDataset(args.data_dir, transform=data_transform)

    # Split: 80% Train, 20% Validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"Training on {len(train_dataset)} images. Validating on {len(val_dataset)} images.")

    # 3. Model Setup
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 4. The Loop
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward Pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward Pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Validation Step
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)

        print(f"Epoch [{epoch + 1}/{args.epochs}] Loss: {avg_loss:.4f} | Val Accuracy: {accuracy:.2f}%")

    # 5. Save Artifacts (Robustly)
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    torch.save(model.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}")


if __name__ == "__main__":
    args = get_args()
    train(args)