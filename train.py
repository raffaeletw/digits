import argparse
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
    # 1. Device Config (Apple Silicon specific optimization)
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
    # We MUST resize images to 64x64 because our Model's Linear layer expects exactly that input size.
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    full_dataset = SignLanguageDataset(args.data_dir, transform=transform)

    # Split: 80% Train, 20% Validation (Standard Science Practice)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"Training on {len(train_dataset)} images. Validating on {len(val_dataset)} images.")

    # 3. Model Setup
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()  # Standard for multi-class classification
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 4. The Loop
    for epoch in range(args.epochs):
        model.train()  # Set mode to training (enables Dropout/BatchNorm)
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # A. Forward Pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # B. Backward Pass (The Learning)
            optimizer.zero_grad()  # Clear old gradients
            loss.backward()  # Calculate new gradients
            optimizer.step()  # Update weights

            running_loss += loss.item()

        # Validation Step (Check how we are doing on unseen data)
        model.eval()  # Set mode to evaluation
        correct = 0
        total = 0
        with torch.no_grad():  # Don't calculate gradients for validation (saves memory)
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)

        print(f"Epoch [{epoch + 1}/{args.epochs}] Loss: {avg_loss:.4f} | Val Accuracy: {accuracy:.2f}%")

    # 5. Save Artifacts
    torch.save(model.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}")


if __name__ == "__main__":
    args = get_args()
    train(args)