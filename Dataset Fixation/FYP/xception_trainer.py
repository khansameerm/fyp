import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import datasets
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import timm
import os
import time
import pynvml  # NVIDIA Temperature Monitoring
from sklearn.metrics import f1_score  # Added F1 Score library

# --- Initialize NVIDIA Thermal Monitor ---
try:
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    monitor_temps = True
    print("✅ NVIDIA Thermal Monitoring Active.")
except Exception as e:
    monitor_temps = False
    print("⚠️ Could not initialize NVIDIA thermal monitor. Training without temp limits.")

# Set seed for reproducible results
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ---------------------------------------------------
# 1. IMAGE TRANSFORMATIONS
# ---------------------------------------------------
train_transforms = transforms.Compose([
    transforms.Resize([299, 299]),
    transforms.ToTensor()
])

# ---------------------------------------------------
# 2. DATASET LOADING
# ---------------------------------------------------
TRAIN_DIR = r"C:\Users\Abdullah Khan\PycharmProjects\Dataset Fixation\xception_dataset\train"
VAL_DIR = r"C:\Users\Abdullah Khan\PycharmProjects\Dataset Fixation\xception_dataset\val"

train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transforms)
val_dataset = datasets.ImageFolder(root=VAL_DIR, transform=train_transforms)

print(f"Classes mapped: {train_dataset.class_to_idx}")
print(f"Training images found: {len(train_dataset)}")
print(f"Validation images found: {len(val_dataset)}")

# ---------------------------------------------------
# 3. DATALOADERS (Batch size 16 for RTX 2050 4GB VRAM)
# ---------------------------------------------------
train_data_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_data_loader = DataLoader(val_dataset, batch_size=16, shuffle=True)

# ---------------------------------------------------
# 4. MODEL SETUP
# ---------------------------------------------------
model = timm.create_model('xception', pretrained=True, num_classes=1)
model = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.BCEWithLogitsLoss()

# Added tracking lists for F1 Scores
train_losses, train_accs, train_f1s = [], [], []
val_losses, val_accs, val_f1s = [], [], []

# ---------------------------------------------------
# 5. TRAINING LOOP WITH THERMAL PROTECTION & F1
# ---------------------------------------------------
for epoch in range(20):
    print("\n=================================")
    print(f"Epoch: {epoch + 1}/20")

    # --- TRAINING PHASE ---
    model.train()
    avg_loss_train = 0
    correct = 0
    total = 0

    # Lists to hold all predictions and labels for F1 calculation
    all_train_preds = []
    all_train_labels = []

    for i, data in enumerate(train_data_loader, 0):

        # --- THERMAL CHECK EVERY BATCH ---
        if monitor_temps:
            current_temp = pynvml.nvmlDeviceGetTemperature(gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
            if current_temp >= 85:
                print(f"\n🔥 WARNING: GPU hit {current_temp}°C! Pausing to cool down...")
                while current_temp > 75:
                    time.sleep(10)
                    current_temp = pynvml.nvmlDeviceGetTemperature(gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
                print(f"❄️ GPU cooled to {current_temp}°C. Resuming training...")
        # ---------------------------------

        inputs, labels = data
        inputs = inputs.to(device)
        labels = labels.unsqueeze(1).to(device).float()

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        avg_loss_train += loss.item()

        predictions = torch.sigmoid(outputs)
        predicted = (predictions > 0.5).float()
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        # Store predictions and labels for F1
        all_train_preds.extend(predicted.cpu().numpy())
        all_train_labels.extend(labels.cpu().numpy())

    epoch_loss = avg_loss_train / len(train_data_loader)
    epoch_acc = correct / total
    epoch_f1 = f1_score(all_train_labels, all_train_preds)  # Calculate Train F1

    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)
    train_f1s.append(epoch_f1)

    print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Train F1: {epoch_f1:.4f}")

    # --- VALIDATION PHASE ---
    model.eval()
    running_loss = 0
    correct = 0
    total = 0

    all_val_preds = []
    all_val_labels = []

    with torch.no_grad():
        for data in val_data_loader:
            inputs, labels = data
            inputs = inputs.to(device)
            labels = labels.unsqueeze(1).to(device).float()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            predictions = torch.sigmoid(outputs)
            predicted = (predictions > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            # Store predictions and labels for Val F1
            all_val_preds.extend(predicted.cpu().numpy())
            all_val_labels.extend(labels.cpu().numpy())

    val_epoch_loss = running_loss / len(val_data_loader)
    val_epoch_acc = correct / total
    val_epoch_f1 = f1_score(all_val_labels, all_val_preds)  # Calculate Val F1

    val_losses.append(val_epoch_loss)
    val_accs.append(val_epoch_acc)
    val_f1s.append(val_epoch_f1)

    print(f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f} | Val F1: {val_epoch_f1:.4f}")


# ---------------------------------------------------
# 6. RESULTS & SAVE
# ---------------------------------------------------
def plot_curves(train_losses, train_accuracies, val_losses, val_accuracies):
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(8, 8))

    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(val_losses, label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Loss vs Epochs')
    ax1.legend()

    ax2.plot(train_accuracies, label='Train Accuracy')
    ax2.plot(val_accuracies, label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy vs Epochs')
    ax2.legend()

    plt.tight_layout()
    plt.show()


plot_curves(train_losses, train_accs, val_losses, val_accs)

# Saving the F1 scores inside the .pt file as well
torch.save({
    'model_state_dict': model.state_dict(),
    'train_losses': train_losses,
    'train_accs': train_accs,
    'train_f1s': train_f1s,
    'val_losses': val_losses,
    'val_accs': val_accs,
    'val_f1s': val_f1s,
}, 'FaceFusion_XceptionNet.pt')

print("\nTraining Complete! Model successfully saved as 'FaceFusion_XceptionNet.pt'")