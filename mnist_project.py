# ============================================
# MNIST ANN Project 
# ============================================

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# ===== Device =====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ============================================
# 1) Hyperparameters
# ============================================

batch_size = 64
epochs = 10

# ============================================
# 2) Load Dataset
# ============================================

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=True,
    transform=transform,
    download=True
)

test_dataset = torchvision.datasets.MNIST(
    root='./data',
    train=False,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

# ============================================
# 3) Build MLP Model
# ============================================

class MLP(nn.Module):

    def __init__(self):
        super(MLP, self).__init__()

        self.network = nn.Sequential(

            # Flatten image
            nn.Flatten(),

            # Hidden Layer 1
            nn.Linear(28 * 28, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Hidden Layer 2
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),

            # Output Layer
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)

# ============================================
# 4) Experiment Function
# ============================================

def train_model(learning_rate):

    model = MLP().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    train_losses = []
    test_losses = []
    accuracies = []

    # ===== Training Loop =====
    for epoch in range(epochs):

        model.train()

        running_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Forward
            outputs = model(images)

            loss = criterion(outputs, labels)

            # Backpropagation
            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        train_losses.append(avg_train_loss)

        # ===================================
        # Evaluation
        # ===================================

        model.eval()

        correct = 0
        total = 0

        test_loss = 0

        with torch.no_grad():

            for images, labels in test_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                test_loss += loss.item()

                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)

                correct += (predicted == labels).sum().item()

        avg_test_loss = test_loss / len(test_loader)

        accuracy = 100 * correct / total

        test_losses.append(avg_test_loss)

        accuracies.append(accuracy)

        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {avg_train_loss:.4f} "
              f"Test Loss: {avg_test_loss:.4f} "
              f"Accuracy: {accuracy:.2f}%")

    return train_losses, test_losses, accuracies

# ============================================
# 5) Experiment 1
# ============================================

print("\n========== Experiment 1 ==========")
print("Learning Rate = 0.001")

train1, test1, acc1 = train_model(0.001)

# ============================================
# 6) Experiment 2
# ============================================

print("\n========== Experiment 2 ==========")
print("Learning Rate = 0.0005")

train2, test2, acc2 = train_model(0.0005)

# ============================================
# 7) Visualization
# ============================================

# ===== Loss Curves =====

plt.figure(figsize=(10,5))

plt.plot(train1, label='Train Loss Exp1')
plt.plot(test1, label='Test Loss Exp1')

plt.plot(train2, label='Train Loss Exp2')
plt.plot(test2, label='Test Loss Exp2')

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Testing Loss")
plt.legend()

plt.show()

# ===== Accuracy Curves =====

plt.figure(figsize=(10,5))

plt.plot(acc1, label='Accuracy Exp1')
plt.plot(acc2, label='Accuracy Exp2')

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Curve")
plt.legend()

plt.show()

# ============================================
# 8) Final Comparison
# ============================================

print("\n========== Final Results ==========")

print(f"Experiment 1 Accuracy: {acc1[-1]:.2f}%")
print(f"Experiment 2 Accuracy: {acc2[-1]:.2f}%")