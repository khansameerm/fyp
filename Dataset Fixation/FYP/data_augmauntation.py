import os
import cv2
import random

# --- SETTINGS ---
# Apna original fake images ka path yahan dalein
INPUT_DIR = r"G:\Arsal fyp\Dataset Fixation\Fake_Faces"
# Naya folder jahan 8000 images save hongi (Originals bhi yahin copy hongi)
OUTPUT_DIR = r"G:\Arsal fyp\Dataset Fixation\Augmented_Fake_Faces"
TARGET_COUNT = 8000


def augment_dataset():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    images = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    current_count = 0

    print("🚀 Pehle original fake images copy ho rahi hain...")
    for file in images:
        img_path = os.path.join(INPUT_DIR, file)
        img = cv2.imread(img_path)
        if img is None: continue

        save_path = os.path.join(OUTPUT_DIR, f"orig_{file}")
        cv2.imwrite(save_path, img)
        current_count += 1

    print(f"✅ Original {current_count} images safe hain. Safe Augmentation shuru ho rahi hai...")

    # Safe techniques array
    techniques = ['flip', 'bright', 'dark']

    while current_count < TARGET_COUNT:
        for file in images:
            if current_count >= TARGET_COUNT:
                break

            img_path = os.path.join(INPUT_DIR, file)
            img = cv2.imread(img_path)
            if img is None: continue

            # Random safe technique choose karna
            choice = random.choice(techniques)

            if choice == 'flip':
                aug_img = cv2.flip(img, 1)  # Horizontal mirror
                prefix = "aug_flip_"

            elif choice == 'bright':
                # Sirf +15 brightness (Texture safe)
                aug_img = cv2.convertScaleAbs(img, alpha=1, beta=15)
                prefix = "aug_bright_"

            elif choice == 'dark':
                # Sirf -15 brightness (Texture safe)
                aug_img = cv2.convertScaleAbs(img, alpha=1, beta=-15)
                prefix = "aug_dark_"

            unique_name = f"{prefix}{random.randint(1000, 9999)}_{file}"
            cv2.imwrite(os.path.join(OUTPUT_DIR, unique_name), aug_img)
            current_count += 1

            if current_count % 500 == 0:
                print(f"🔄 Progress: {current_count} / {TARGET_COUNT} images ready...")

    print(f"\n🎉 Dataset successfully aur SAFELY 8000 images tak expand ho gaya hai!")


if __name__ == "__main__":
    augment_dataset()