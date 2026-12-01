import os
import cv2
from mtcnn import MTCNN

# Initialize the MTCNN face detector once
detector = MTCNN()
IMAGE_SIZE = (299, 299)


def crop_single_image():
    print("=" * 40)
    # Ask the user to paste the path
    img_path = input("Paste the image path from your PC here: ").strip()

    # Clean up the path (Windows "Copy as path" often adds invisible quote marks)
    img_path = img_path.strip('"').strip("'")

    if not os.path.exists(img_path):
        print(f"❌ Error: Could not find the file at: {img_path}")
        return

    print("🔍 Analyzing image for faces...")

    # Read the image using OpenCV
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Error: OpenCV could not read the image. It might be corrupted.")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    try:
        # Detect faces
        faces = detector.detect_faces(img_rgb)
    except Exception as e:
        print(f"❌ Error during MTCNN detection: {e}")
        return

    if not faces:
        print("⚠️ No face detected in this image! Try another one.")
        return

    # Grab the bounding box of the first (most prominent) face detected
    x, y, width, height = faces[0]['box']

    # Ensure coordinates don't go off the edge of the image
    x, y = max(0, x), max(0, y)

    # Crop the face using array slicing
    cropped_face = img_rgb[y:y + height, x:x + width]

    if cropped_face.size == 0:
        print("❌ Error: Invalid crop dimensions.")
        return

    # Resize exactly to 299x299 so XceptionNet can read it later
    resized_face = cv2.resize(cropped_face, IMAGE_SIZE)

    # Convert back to BGR so OpenCV can save it correctly
    final_img = cv2.cvtColor(resized_face, cv2.COLOR_RGB2BGR)

    # Save it in the exact same folder with "cropped_" added to the front
    dir_name, original_filename = os.path.split(img_path)
    save_path = os.path.join(dir_name, f"cropped_{original_filename}")

    cv2.imwrite(save_path, final_img)

    print(f"✅ Success! Cropped face saved as:")
    print(f"📁 {save_path}")
    print("=" * 40)


if __name__ == "__main__":
    crop_single_image()