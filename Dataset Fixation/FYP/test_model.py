import torch
from torchvision import transforms
from PIL import Image
import timm
import os

# --- 1. SETTINGS ---
# TODO: Put the path to ANY image here (Real or Fake)
IMAGE_PATH = r"C:\Users\hp\Downloads\300TestingImages\300TestingImages\Img_7.jpg"
MODEL_PATH = 'FaceFusion_XceptionNet_Final.pt'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 2. LOAD THE SAVED MODEL ---
print("Loading model...")
# We use pretrained=False here because we are loading YOUR weights, not Google's
model = timm.create_model('xception', pretrained=False, num_classes=1)

# Load the .pt file safely
checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)

# Put the model in Evaluation Mode (shuts off training nodes like Dropout)
model.eval()

# --- 3. PREPARE THE IMAGE ---
if not os.path.exists(IMAGE_PATH):
    print(f"❌ Error: Cannot find image at {IMAGE_PATH}")
    exit()

transform = transforms.Compose([
    transforms.Resize([299, 299]),  # Must match training size
    transforms.ToTensor()
])

# Open image, ensure it has RGB channels, and apply transforms
image = Image.open(IMAGE_PATH).convert('RGB')
input_tensor = transform(image).unsqueeze(0).to(device)  # Add batch dimension

# --- 4. MAKE THE PREDICTION ---
print("Analyzing image...")
with torch.no_grad():  # Tells PyTorch not to calculate gradients (saves memory)
    output = model(input_tensor)

    # Convert raw output to a probability percentage (0.0 to 1.0)
    probability = torch.sigmoid(output).item()

# --- 5. PRINT RESULTS ---
print("\n" + "=" * 30)
# Remember from Phase 1: Class 0 is Fake, Class 1 is Real
if probability >= 0.5:
    confidence = probability * 100
    print(f"🎯 PREDICTION: REAL")
    print(f"📊 CONFIDENCE: {confidence:.2f}%")
else:
    # If it's below 0.5, it's fake. We subtract from 1 to get the 'Fake' confidence.
    confidence = (1.0 - probability) * 100
    print(f"🚨 PREDICTION: FAKE (FaceFusion Detected)")
    print(f"📊 CONFIDENCE: {confidence:.2f}%")
print("=" * 30 + "\n")