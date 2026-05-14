import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms as v2
from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from torchvision.models import densenet121, DenseNet121_Weights
from tqdm import tqdm

def main():

    # =========================
    # TRANSFORMS (IMPORTANT)
    # =========================
    preprocess = v2.Compose([
        v2.Resize((224, 224)),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(15),
        v2.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        v2.Grayscale(num_output_channels=3),
        v2.ToTensor(),
        v2.Normalize(mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225])
    ])

    # =========================
    # DATASET
    # =========================
    full_dataset = datasets.ImageFolder(
        root='C:\\cnn_medical\\chest_xray\\data\\raw\\cnn_medical_hf\\train',
        transform=preprocess
    )

    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    test_dataset = datasets.ImageFolder(
        root='C:\\cnn_medical\\chest_xray\\data\\raw\\cnn_medical_hf\\test',
        transform=preprocess
    )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)

    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("Test size:", len(test_dataset))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = densenet121(weights=DenseNet121_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    num_epochs = 8
    best_val_acc = 0
    patience = 3
    counter = 0
    for epoch in range(num_epochs):
        model.train()
        correct = 0
        total = 0
        loop = tqdm(train_loader)
        for batch_idx, (images, labels) in enumerate(loop):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loop.set_description(f"Epoch [{epoch+1}/{num_epochs}]")
            loop.set_postfix(loss=loss.item())

        train_acc = 100 * correct / total
        print(f"Train Accuracy: {train_acc:.2f}%")

        # =========================
        # VALIDATION
        # =========================
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = 100 * correct / total
        print(f"Validation Accuracy: {val_acc:.2f}%")

        scheduler.step()

        # =========================
        # EARLY STOPPING
        # =========================
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_densenet.pth")
            print("✅ Model improved and saved!")
            counter = 0
        else:
            counter += 1
            print(f"⚠️ No improvement ({counter}/{patience})")

            if counter >= patience:
                print("⛔ Early stopping triggered")
                break

        # =========================
        # FINE-TUNING (UNFREEZE)
        # =========================
        if epoch == 2:
            print("🔓 Unfreezing full model...")
            for param in model.parameters():
                param.requires_grad = True

            optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # =========================
    # TESTING
    # =========================
    model.load_state_dict(torch.load("best_densenet.pth"))
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_acc = 100 * correct / total
    print(f"\n🎯 Final Test Accuracy: {test_acc:.2f}%")

# =========================
# WINDOWS FIX
# =========================
if __name__ == "__main__":
    main()