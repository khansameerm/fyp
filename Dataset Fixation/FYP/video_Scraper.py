import os
import cv2
from mtcnn import MTCNN

# --- SETTINGS ---
ROOT_DIR = r"G:\Arsal fyp\Dataset Fixation\Extracted_Frames"
OUTPUT_DIR = r"G:\Arsal fyp\Dataset Fixation\Fake_Faces"
PADDING = -0.2
MIN_CONFIDENCE = 0.95

# device='cuda' hatana zaroori hai kyunke yeh parameter valid nahi hai
detector = MTCNN()

def crop_faces():
    print("🚀 Auto-Cleaning Face-Only cropping start...")
    for root, _, files in os.walk(ROOT_DIR):
        folder_name = os.path.basename(root)

        for file in files:
            if not file.lower().endswith(('.jpg', '.png')): continue

            img_path = os.path.join(root, file)
            img = cv2.imread(img_path)
            if img is None: continue

            # Confidence detection
            faces = detector.detect_faces(img)

            for face in faces:
                # Sirf high-confidence faces ko accept karo[cite: 2]
                if face['confidence'] < MIN_CONFIDENCE:
                    continue

                x, y, w, h = face['box']
                pad_w = int(w * abs(PADDING))
                pad_h = int(h * abs(PADDING))

                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(img.shape[1], x + w + pad_w)
                y2 = min(img.shape[0], y + h + pad_h)

                crop = img[y1:y2, x1:x2]
                if crop.size == 0: continue

                os.makedirs(OUTPUT_DIR, exist_ok=True)
                unique_name = f"{folder_name}_{file}"
                cv2.imwrite(os.path.join(OUTPUT_DIR, unique_name), crop)
                print(f"✅ Clean face saved: {unique_name}")

if __name__ == "__main__":
    crop_faces()