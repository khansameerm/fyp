import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import datasets
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split
import timm
import os
import time
import pynvml
from sklearn.metrics import f1_score

# --- Initialize NVIDIA Thermal Monitor ---
try:
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    monitor_temps = True
    print("✅ NVIDIA Thermal Monitoring Active.")
except Exception as e:
    monitor_temps = False
    print("⚠️ Could not initialize NVIDIA thermal monitor. Training without temp limits.")

torch.manual_seed(42)
# Yeh line automatically GPU detect karegi jab aap nayi PyTorch installation kar lenge
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ---------------------------------------------------
# 1. IMAGE TRANSFORMATIONS
# ---------------------------------------------------
train_transforms = transforms.Compose([
    transforms.Resize([299, 299]),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ---------------------------------------------------
# 2. AUTO DATASET LOADING & SPLITTING
# ---------------------------------------------------
DATA_DIR = r"G:\Arsal fyp\Dataset Fixation\FYP\Final_Video_Dataset"

full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=train_transforms)

# 80% Train, 20% Validation Auto-Split
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

print(f"Classes mapped: {full_dataset.class_to_idx}")
print(f"Total images: {len(full_dataset)}")
print(f"Training images: {train_size} | Validation images: {val_size}")

# ---------------------------------------------------
# 3. DATALOADERS
# ---------------------------------------------------
train_data_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_data_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# ---------------------------------------------------
# 4. MODEL, OPTIMIZER & SCHEDULER SETUP
# ---------------------------------------------------
model = timm.create_model('xception', pretrained=True, num_classes=1)
model = model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
criterion = nn.BCEWithLogitsLoss()

# ERROR FIXED: Removed verbose=True
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

# Early Stopping variables
patience = 5
epochs_no_improve = 0
best_val_loss = float('inf')

# Tracking lists
train_losses, train_accs, train_f1s = [], [], []
val_losses, val_accs, val_f1s = [], [], []
start_epoch = 0

# ---------------------------------------------------
# 4.5. CHECKPOINT LOADING
# ---------------------------------------------------
CHECKPOINT_PATH = 'FaceFusion_Checkpoint.pt'
BEST_MODEL_PATH = 'Best_XceptionNet_Model.pt'

if os.path.exists(CHECKPOINT_PATH):
    print(f"\n🔄 Found checkpoint '{CHECKPOINT_PATH}'. Loading previous progress...")
    checkpoint = torch.load(CHECKPOINT_PATH)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))

    train_losses = checkpoint['train_losses']
    train_accs = checkpoint['train_accs']
    train_f1s = checkpoint['train_f1s']
    val_losses = checkpoint['val_losses']
    val_accs = checkpoint['val_accs']
    val_f1s = checkpoint['val_f1s']

    print(f"✅ Successfully resumed from Epoch {start_epoch}!")
else:
    print("\n▶️ No checkpoint found. Starting fresh from Epoch 1.")

# ---------------------------------------------------
# 5. TRAINING LOOP
# ---------------------------------------------------
TOTAL_EPOCHS = 30

for epoch in range(start_epoch, TOTAL_EPOCHS):
    print("\n" + "=" * 35)
    print(f"Epoch: {epoch + 1}/{TOTAL_EPOCHS}")

    # --- TRAINING PHASE ---
    model.train()
    avg_loss_train = 0
    correct = 0
    total = 0
    all_train_preds, all_train_labels = [], []

    for i, data in enumerate(train_data_loader, 0):
        # --- THERMAL CHECK ---
        if monitor_temps:
            current_temp = pynvml.nvmlDeviceGetTemperature(gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
            if current_temp >= 85:
                print(f"\n🔥 WARNING: GPU hit {current_temp}°C! Pausing to cool down...")
                while current_temp > 75:
                    time.sleep(10)
                    current_temp = pynvml.nvmlDeviceGetTemperature(gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
                print(f"❄️ GPU cooled to {current_temp}°C. Resuming training...")
        # ---------------------

        inputs, labels = data
        inputs, labels = inputs.to(device), labels.unsqueeze(1).to(device).float()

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

        all_train_preds.extend(predicted.cpu().numpy())
        all_train_labels.extend(labels.cpu().numpy())

    epoch_loss = avg_loss_train / len(train_data_loader)
    epoch_acc = correct / total
    epoch_f1 = f1_score(all_train_labels, all_train_preds)

    train_losses.append(epoch_loss)
    train_accs.append(epoch_acc)
    train_f1s.append(epoch_f1)

    print(f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Train F1: {epoch_f1:.4f}")

    # --- VALIDATION PHASE ---
    model.eval()
    running_loss = 0
    correct = 0
    total = 0
    all_val_preds, all_val_labels = [], []

    with torch.no_grad():
        for data in val_data_loader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.unsqueeze(1).to(device).float()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()

            predictions = torch.sigmoid(outputs)
            predicted = (predictions > 0.5).float()

            correct += (predicted == labels).sum().item()
            total += labels.size(0)

            all_val_preds.extend(predicted.cpu().numpy())
            all_val_labels.extend(labels.cpu().numpy())

    val_epoch_loss = running_loss / len(val_data_loader)
    val_epoch_acc = correct / total
    val_epoch_f1 = f1_score(all_val_labels, all_val_preds)

    val_losses.append(val_epoch_loss)
    val_accs.append(val_epoch_acc)
    val_f1s.append(val_epoch_f1)

    print(f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f} | Val F1: {val_epoch_f1:.4f}")

    scheduler.step(val_epoch_loss)

    # --- EARLY STOPPING & SAVING BEST MODEL ---
    if val_epoch_loss < best_val_loss:
        best_val_loss = val_epoch_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"🌟 New Best Model Saved with Val Loss: {best_val_loss:.4f}")
    else:
        epochs_no_improve += 1
        print(f"⚠️ No improvement for {epochs_no_improve} epoch(s).")

    # --- AUTO-SAVE REGULAR CHECKPOINT ---
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'train_accs': train_accs,
        'train_f1s': train_f1s,
        'val_losses': val_losses,
        'val_accs': val_accs,
        'val_f1s': val_f1s,
    }, CHECKPOINT_PATH)
    print(f"💾 Checkpoint saved for Epoch {epoch + 1}")

    if epochs_no_improve >= patience:
        print(f"\n🛑 EARLY STOPPING TRIGGERED! Model stopped improving after {epoch + 1} epochs.")
        break


# ---------------------------------------------------
# 6. RESULTS & FINAL PLOT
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
print("\n🎉 Training Complete! You can now use 'Best_XceptionNet_Model.pt' for predictions.")