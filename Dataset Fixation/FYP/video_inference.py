import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
import cv2
import numpy as np
import os
import urllib.request

# --- Setup Device ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running inference on: {device}")

# --- 1. Load Trained Model ---
model = timm.create_model('legacy_xception', pretrained=False, num_classes=1)
model.load_state_dict(torch.load('Best_XceptionNet_Model.pt', map_location=device, weights_only=True))
model = model.to(device)
model.eval()

# --- 2. Image Transformations ---
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize([299, 299]),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def predict_face(face_img):
    img = transform(face_img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img)
        prediction = torch.sigmoid(output).item()

    label = "Real" if prediction > 0.5 else "Fake"
    return label, prediction


# --- 3. Auto-Download Face Detector ---
cascade_path = 'haarcascade_frontalface_default.xml'
if not os.path.exists(cascade_path):
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
        cascade_path)
face_cascade = cv2.CascadeClassifier(cascade_path)

# --- 4. Main Video Processing Loop ---
video_path = r"C:\Users\khans\Downloads\Arsal fyp\Arsal fyp\Dataset Fixation\Generated_Fakes\video4_fake.mp4"  # APNI VIDEO KA PATH DAALEIN
cap = cv2.VideoCapture(video_path)

# Window Setup (Zoom masla fix karne ke liye)
vid_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
vid_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
display_width = 800
display_height = int(display_width * (vid_height / vid_width))
cv2.namedWindow('Deepfake Detection', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Deepfake Detection', display_width, display_height)

print("▶️ Processing video... Press 'q' to stop.")

# --- FRAME SKIPPING LOGIC ---
process_every_n_frames = 7  # Model har teesray frame ko process karega, speed 3x fast ho jayegi
frame_count = 0
tracked_faces = []  # Pichle frame ka data save rakhne ke liye

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Sirf har Nth frame par heavy processing hogi
    if frame_count % process_every_n_frames == 0:
        tracked_faces = []  # Purana data clear karein
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Face detection (yeh CPU par thora slow hota hai)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

        for (x, y, w, h) in faces:
            pad = 20
            y1, y2 = max(0, y - pad), min(frame.shape[0], y + h + pad)
            x1, x2 = max(0, x - pad), min(frame.shape[1], x + w + pad)

            cropped_face = frame[y1:y2, x1:x2]

            if cropped_face.shape[0] > 0 and cropped_face.shape[1] > 0:
                # XceptionNet Inference
                label, confidence = predict_face(cropped_face)
                color = (0, 255, 0) if label == "Real" else (0, 0, 255)

                # Naye result ko list mein save kar lein
                tracked_faces.append((x1, y1, x2, y2, label, confidence, color))

    # Naye frames pe boxes draw karein (Chahe model ne check kiya ho ya pichla saved ho)
    for (x1, y1, x2, y2, label, confidence, color) in tracked_faces:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} ({confidence:.2f})", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow('Deepfake Detection', frame)

    # Delay 1 ms rakhna hai taake processing ke ilawa aur koi delay na aaye
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    frame_count += 1

cap.release()
cv2.destroyAllWindows()
print("✅ Processing finished.")