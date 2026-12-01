import os
import cv2
from mtcnn import MTCNN
import random
from tqdm import tqdm

# --- CONFIGURATION ---
INPUT_DIR = r"C:\Users\Abdullah Khan\PycharmProjects\Dataset Fixation\Final_Dataset"
OUTPUT_DIR = r"C:\Users\Abdullah Khan\PycharmProjects\Dataset Fixation\xception_dataset"
IMAGE_SIZE = (299, 299)
SPLIT_RATIO = 0.8

# Mapping your folder names to what XceptionNet expects
FOLDER_MAPPING = {
    "Original": "Real",
    "Deepfake": "Fake"
}


def setup_directories():
    """Creates the train/val folder structure."""
    folders = [
        os.path.join(OUTPUT_DIR, "train", "Real"),
        os.path.join(OUTPUT_DIR, "train", "Fake"),
        os.path.join(OUTPUT_DIR, "val", "Real"),
        os.path.join(OUTPUT_DIR, "val", "Fake")
    ]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
    return folders


def crop_and_save_faces(input_folder, output_folder):
    """Detects face, crops it, resizes it, and splits into train/val."""
    detector = MTCNN()
    input_path = os.path.join(INPUT_DIR, input_folder)

    # Grab all images in the folder
    images = [f for f in os.listdir(input_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    if not images:
        print(f"No images found in {input_path}!")
        return

    # Shuffle for random train/val split
    random.shuffle(images)
    train_count = int(len(images) * SPLIT_RATIO)

    print(f"\nProcessing '{input_folder}' images...")

    for i, img_name in enumerate(tqdm(images)):
        img_path = os.path.join(input_path, img_name)
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)

        # --- THE FIX: Try-Except Block ---
        try:
            # Detect faces
            faces = detector.detect_faces(img)
        except ValueError:
            # If MTCNN passes an empty array and crashes TF, skip this image
            continue
        except Exception as e:
            # Catch any other corrupted image errors
            continue
        # ---------------------------------

        if faces:
            # Get the coordinates of the most prominent face
            x, y, width, height = faces[0]['box']

            # Ensure coordinates are within image boundaries
            x, y = max(0, x), max(0, y)

            # Crop the face
            cropped_face = img[y:y + height, x:x + width]

            # Catch cases where the crop is empty/invalid
            if cropped_face.size == 0:
                continue

            # Resize to 299x299 for XceptionNet
            resized_face = cv2.resize(cropped_face, IMAGE_SIZE)

            # Convert back to BGR for saving with OpenCV
            final_img = cv2.cvtColor(resized_face, cv2.COLOR_RGB2BGR)

            # Determine destination (train or val)
            folder_type = "train" if i < train_count else "val"
            save_path = os.path.join(OUTPUT_DIR, folder_type, output_folder, f"cropped_{img_name}")

            cv2.imwrite(save_path, final_img)


if __name__ == "__main__":
    print("Setting up directory structure...")
    setup_directories()

    # Process the folders using the mapping
    for input_name, output_name in FOLDER_MAPPING.items():
        folder_path = os.path.join(INPUT_DIR, input_name)
        if os.path.exists(folder_path):
            crop_and_save_faces(input_name, output_name)
        else:
            print(f"Could not find the folder at {folder_path}")

    print("\nPhase 1 Complete! Dataset is ready for XceptionNet.")