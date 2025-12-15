import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

# Import our custom modules
from src.data import SignLanguageDataset
from src.model import SimpleCNN


def get_args():
    parser = argparse.ArgumentParser(description="Train the Sign Language Recognizer")
    parser.add_argument('--epochs', type=int, default=20, help='Increased epochs for lower LR')
    parser.add_argument('--lr', type=float, default=0.0001, help='LOWER Learning rate (Crucial fix)')
    parser.add_argument('--batch_size', type=int, default=16, help='Smaller batch size for stability')
    parser.add_argument('--data_dir', type=str, default='data/raw', help='Path to dataset')
    parser.add_argument('--save_path', type=str, default='models/best_model.pth', help='Where to save the result')
    return parser.parse_args()


def train(args):
    # 1. Device Config
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Data Preparation - SIMPLIFIED
    # We removed RandomResizedCrop. It was likely making images unreadable.
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(10),  # Gentle rotation only
        transforms.ToTensor(),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    train_path = os.path.join(args.data_dir, 'train')
    test_path = os.path.join(args.data_dir, 'test')

    # 3. Verify Folders
    print(f"Checking folders...")
    # Instantiate dataset just to print the class mapping (debug check)
    temp_ds = SignLanguageDataset(train_path, transform=train_transform)

    train_dataset = SignLanguageDataset(train_path, transform=train_transform)
    val_dataset = SignLanguageDataset(test_path, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # 4. Model Setup
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)  # Using the lower LR

    print("Starting Training...")

    # 5. The Loop
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Validation Step
        model.eval()
        correct = 0
        total = 0

        # DEBUG: Track what the model is predicting
        all_preds = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())

        accuracy = 100 * correct / total
        avg_loss = running_loss / len(train_loader)

        # Check if model is only guessing one thing
        unique_preds = set(all_preds)

        print(f"Epoch [{epoch + 1}/{args.epochs}] Loss: {avg_loss:.4f} | Val Acc: {accuracy:.2f}%")

        if len(unique_preds) == 1:
            print(f"⚠️ WARNING: Model is collapsing! It only predicts: {list(unique_preds)[0]}")

    # 6. Save Artifacts
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}")


if __name__ == "__main__":
    args = get_args()
    train(args)