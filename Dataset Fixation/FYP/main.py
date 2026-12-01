import os
import shutil
import base64
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from mtcnn import MTCNN
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

# --- APP INITIALIZATION ---
app = FastAPI(title="Deepfake Detection API (Unified)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp_videos"
TEMP_DIR.mkdir(exist_ok=True)


def _load_checkpoint_weights(model: torch.nn.Module, model_path: Path) -> None:
    """Load model weights from a raw state_dict or training checkpoint dict."""
    if not model_path.exists():
        raise FileNotFoundError(f"Required model weights not found: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)


cancel_video_flag = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Running inference on: {device}")

detector = MTCNN()

# =================================================================
# 1. IMAGE PROCESSING SETUP (From perfectly working Image Code)
# =================================================================
IMAGE_MODEL_PATH = BASE_DIR / 'FaceFusion_XceptionNet_Final.pt'
image_model = timm.create_model('xception', pretrained=False, num_classes=1)
_load_checkpoint_weights(image_model, IMAGE_MODEL_PATH)

image_model.to(device)
image_model.eval()
 
image_target_layer = None
for name, module in image_model.named_modules():
    if isinstance(module, torch.nn.Conv2d):
        image_target_layer = module 

# No ImageNet Normalization for Images
image_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize([299, 299]),
    transforms.ToTensor(),
])


# =================================================================
# 2. VIDEO PROCESSING SETUP (From perfectly working Video Code)
# =================================================================
VIDEO_MODEL_PATH = BASE_DIR / 'Best_XceptionNet_Model.pt'
video_model = timm.create_model('legacy_xception', pretrained=False, num_classes=1)
_load_checkpoint_weights(video_model, VIDEO_MODEL_PATH)

video_model.to(device)
video_model.eval()

# Normalized Transform for Videos
video_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize([299, 299]),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

cascade_path = BASE_DIR / 'haarcascade_frontalface_default.xml'
if not cascade_path.exists():
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
        str(cascade_path))
face_cascade = cv2.CascadeClassifier(str(cascade_path))

def predict_face_video(face_img_bgr):
    """Helper function exclusively for the Video analysis pipeline"""
    img_rgb = cv2.cvtColor(face_img_bgr, cv2.COLOR_BGR2RGB)
    img = video_transform(img_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        output = video_model(img)
        prob = torch.sigmoid(output).item()

    label = "Real" if prob > 0.5 else "Fake"
    confidence = (prob * 100) if prob > 0.5 else ((1.0 - prob) * 100)
    return label, confidence


# =================================================================
# 3. API ENDPOINTS
# =================================================================

@app.post("/analyze")
async def analyze_media(file: UploadFile = File(...)):
    """Handles Image processing using the Image-specific configuration."""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            return JSONResponse(status_code=400, content={"detail": "Invalid image file."})

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # MTCNN Face Detection
        faces = detector.detect_faces(img_rgb)
        if faces:
            x, y, w, h = faces[0]['box']
            x, y = max(0, x), max(0, y)
            face_crop = img_rgb[y:y + h, x:x + w]
            bbox = [x, y, w, h]
        else:
            face_crop = img_rgb
            bbox = [0, 0, img_rgb.shape[1], img_rgb.shape[0]]

        if face_crop.size == 0:
            face_crop = img_rgb

        # Inference on Image Model
        input_tensor = image_transform(face_crop).unsqueeze(0).to(device)

        with torch.no_grad():
            output = image_model(input_tensor)
            prob = torch.sigmoid(output).item()

        label = "REAL" if prob >= 0.5 else "DEEPFAKE"
        confidence = prob * 100 if prob >= 0.5 else (1.0 - prob) * 100

        # Grad-CAM Generation
        heatmap_base64 = ""
        if image_target_layer is not None:
            try:
                cam_input = input_tensor.clone().detach().requires_grad_(True)
                cam = GradCAM(model=image_model, target_layers=[image_target_layer])
                targets = [ClassifierOutputTarget(0)]

                grayscale_cam = cam(input_tensor=cam_input, targets=targets)[0, :]

                face_crop_resized = cv2.resize(face_crop, (299, 299))
                rgb_crop_float = np.float32(face_crop_resized) / 255.0

                visualization = show_cam_on_image(rgb_crop_float, grayscale_cam, use_rgb=True)

                _, buffer = cv2.imencode('.jpg', cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
                encoded_str = base64.b64encode(buffer).decode('utf-8')

                heatmap_base64 = f"data:image/jpeg;base64,{encoded_str}"
            except Exception as cam_err:
                print(f"GradCAM generation error: {cam_err}")

        return {
            "label": label,
            "confidence": round(confidence, 2),
            "heatmap_base64": heatmap_base64,
            "bbox": bbox
        }

    except Exception as e:
        print(f"Error during analysis: {e}")
        return JSONResponse(status_code=500, content={"detail": str(e)})


@app.post("/cancel-video")
async def cancel_video():
    """Endpoint called when the user clicks the cross on the frontend modal"""
    global cancel_video_flag
    cancel_video_flag = True
    print("🛑 Cancellation signal received from frontend modal.")
    return {"status": "Processing halted successfully."}


@app.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...)):
    """Handles Video processing using the Video-specific configuration."""
    global cancel_video_flag
    cancel_video_flag = False

    input_path = TEMP_DIR / file.filename
    window_title = 'API Real-Time Deepfake Detection'

    try:
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        cap = cv2.VideoCapture(str(input_path))

        vid_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        vid_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        display_width = 800
        display_height = int(display_width * (vid_height / vid_width))

        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_title, display_width, display_height)

        # FIX: Changed from average array to strict vote counters
        fake_votes = 0
        real_votes = 0
        fake_confidences = []
        real_confidences = []
        total_faces_analyzed = 0
        frame_count = 0
        process_every_n_frames = 7
        tracked_faces = []

        while cap.isOpened():
            if cancel_video_flag:
                print("❌ Loop terminated: User closed frontend modal report.")
                break

            if cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1:
                print("❌ Loop terminated: User closed the desktop pop-up window.")
                break

            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % process_every_n_frames == 0:
                tracked_faces = []
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

                for (x, y, w, h) in faces:
                    pad = 20
                    y1, y2 = max(0, y - pad), min(frame.shape[0], y + h + pad)
                    x1, x2 = max(0, x - pad), min(frame.shape[1], x + w + pad)
                    cropped_face = frame[y1:y2, x1:x2]

                    if cropped_face.shape[0] > 0 and cropped_face.shape[1] > 0:
                        label, confidence = predict_face_video(cropped_face)
                        color = (0, 255, 0) if label == "Real" else (0, 0, 255)

                        # FIX: Count exact face verdicts instead of pushing to an average array
                        total_faces_analyzed += 1
                        if label == "Fake":
                            fake_votes += 1
                            fake_confidences.append(confidence)
                        else:
                            real_votes += 1
                            real_confidences.append(confidence)

                        tracked_faces.append((x1, y1, x2, y2, label, confidence, color))

            for (x1, y1, x2, y2, label, confidence, color) in tracked_faces:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ({confidence:.2f}%)", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            cv2.imshow(window_title, frame)

            if frame_count == 0:
                cv2.setWindowProperty(window_title, cv2.WND_PROP_TOPMOST, 1)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_count += 1

        cap.release()
        try:
            cv2.destroyWindow(window_title)
        except:
            pass

        if input_path.exists():
            os.remove(input_path)

        if cancel_video_flag:
            return {"processed_video_path": "Analysis stopped mid-way by user signal."}

        if total_faces_analyzed == 0:
            return {"processed_video_path": "Verdict: UNKNOWN | No faces detected in video."}

        # FIX: The Single Fake Face Rule
        # Agar pooray video mein ek bhi face fake aya hai, toh overall video DEEPFAKE declare hogi
        if fake_votes > 0:
            final_label = "DEEPFAKE"
            reason = f"Manipulation detected in {fake_votes} out of {total_faces_analyzed} facial frames."
            avg_confidence = sum(fake_confidences) / len(fake_confidences)
        else:
            final_label = "REAL"
            reason = f"No manipulation found across {real_votes} facial frames."
            avg_confidence = sum(real_confidences) / len(real_confidences)

        return {
            "processed_video_path": f"Verdict: {final_label} | {reason}",
            "confidence": round(avg_confidence, 2)
        }

    except Exception as e:
        if 'cap' in locals() and cap.isOpened(): cap.release()
        try:
            cv2.destroyWindow(window_title)
        except:
            pass
        if input_path.exists(): os.remove(input_path)
        return JSONResponse(status_code=500, content={"detail": f"Video processing error: {str(e)}"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)