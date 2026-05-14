import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import transforms as v2
from torchvision import datasets
from torch.utils.data import DataLoader
from torchvision.models import densenet121
from sklearn.metrics import confusion_matrix, classification_report

# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# PREPROCESS (same as training)
# =========================
preprocess = v2.Compose([
    v2.Resize((224, 224)),
    v2.Grayscale(num_output_channels=3),
    v2.ToTensor(),
    v2.Normalize(mean=[0.485, 0.456, 0.406],
                 std=[0.229, 0.224, 0.225])
])

# =========================
# LOAD TEST DATASET
# =========================
test_dataset = datasets.ImageFolder(
    root=r"C:\cnn_medical\chest_xray\data\raw\cnn_medical_hf\test",
    transform=preprocess
)

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# =========================
# LOAD MODEL
# =========================
model = densenet121()
model.classifier = torch.nn.Linear(model.classifier.in_features, 2)

model.load_state_dict(torch.load("best_densenet.pth", map_location=device))
model.to(device)
model.eval()

# =========================
# GET PREDICTIONS
# =========================
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# =========================
# CONFUSION MATRIX
# =========================
cm = confusion_matrix(all_labels, all_preds)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# =========================
# CLASSIFICATION REPORT
# =========================
print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=["Normal", "Pneumonia"]))

# =========================
# ACCURACY GRAPH (MANUAL VALUES)
# =========================
train_acc = [98.17, 98.53, 99.01, 99.17]
val_acc = [98.47, 97.89, 99.23, 99.62]

epochs = range(1, len(train_acc)+1)

plt.figure()
plt.plot(epochs, train_acc, label="Train Accuracy")
plt.plot(epochs, val_acc, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.savefig("accuracy_graph.png")
plt.show()