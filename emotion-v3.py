import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
import optuna
import plotly.express as px
import seaborn as sns

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Custom Dataset for FER2013
class FER2013Dataset(Dataset):
    def __init__(self, csv_file, train=True, transform=None):
        self.data = pd.read_csv(csv_file)
        self.train = train
        self.transform = transform
        if train:
            self.labels = self.data['emotion'].values
        self.images = np.array([np.fromstring(p, dtype=int, sep=' ') for p in self.data['pixels']])
        self.images = self.images.reshape(-1, 48, 48).astype(np.uint8)

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        if self.transform:
            image = self.transform(image)
        if self.train:
            label = self.labels[idx]
            return image, label
        return image

# Define CNN Model with Batch Normalization and Dropout
class EmotionCNN(nn.Module):
    def __init__(self):
        super(EmotionCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.fc1 = nn.Linear(128 * 6 * 6, 512)
        self.fc2 = nn.Linear(512, 7)
        self.dropout = nn.Dropout(0.5)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')

    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = self.pool(self.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x

# Data Exploration
def explore_data(train_csv):
    data = pd.read_csv(train_csv)
    print("Class Distribution:")
    sns.countplot(x=data['emotion'])
    plt.show()
    
    sample_images = data.sample(6)
    fig, axes = plt.subplots(1, 6, figsize=(12, 4))
    for i, row in sample_images.iterrows():
        img = np.array(row['pixels'].split(), dtype=int).reshape(48, 48)
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"Label: {row['emotion']}")
        axes[i].axis('off')
    plt.show()

explore_data("./data/train.csv")

# Data Augmentation and Transformation
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load Train and Test Datasets
full_train_dataset = FER2013Dataset("./data/train.csv", train=True, transform=transform)
test_dataset = FER2013Dataset("./data/test.csv", train=False, transform=transform)

# Split training into training and validation
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# Initialize Model, Loss, and Optimizer
model = EmotionCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training Function with Accuracy Calculation
def train_model(model, train_loader, val_loader, epochs=10):
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []
    for epoch in range(epochs):
        model.train()
        total_loss, correct_train, total_train = 0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct_train += (predicted == labels).sum().item()
            total_train += labels.size(0)
        train_losses.append(total_loss / len(train_loader))
        train_accuracies.append(correct_train / total_train)
        
        # Validation
        model.eval()
        val_loss, correct_val, total_val = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                correct_val += (predicted == labels).sum().item()
                total_val += labels.size(0)
        val_losses.append(val_loss / len(val_loader))
        val_accuracies.append(correct_val / total_val)
        
        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_losses[-1]:.4f}, Train Acc: {train_accuracies[-1]:.4f}, "
              f"Val Loss: {val_losses[-1]:.4f}, Val Acc: {val_accuracies[-1]:.4f}")
    
    # Plot Loss and Accuracy Curves using Plotly
    fig = px.line(x=range(epochs), y=[train_losses, val_losses], labels={"x": "Epochs", "y": "Loss"},
                  title="Training and Validation Loss", template="plotly_dark")
    fig.show()
    fig_acc = px.line(x=range(epochs), y=[train_accuracies, val_accuracies], labels={"x": "Epochs", "y": "Accuracy"},
                       title="Training and Validation Accuracy", template="plotly_dark")
    fig_acc.show()
    return model

trained_model = train_model(model, train_loader, val_loader, epochs=10)

# Evaluate Model on Test Set
def evaluate_model(model, test_loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += images.size(0)
    print(f"Test Accuracy: {correct / total:.4f}")

evaluate_model(trained_model, test_loader)
