import os
import cv2
import shutil

# --- SETTINGS ---
# Yeh root folder ka path hai jahan aapke saare sub-folders hain
ROOT_INPUT_DIR = r"G:\Arsal fyp\Dataset Fixation\Extracted_Frames"
OUTPUT_DIR = r"G:\Arsal fyp\Dataset Fixation\Real_Images"


def recursive_sort():
    os.makedirs(os.path.join(OUTPUT_DIR, "Male"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "Female"), exist_ok=True)

    male_count = 1
    female_count = 1

    # Saare folders aur files ko traverse karna
    for root, dirs, files in os.walk(ROOT_INPUT_DIR):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)

                img = cv2.imread(img_path)
                if img is None: continue

                # Screen size set karna
                display_img = cv2.resize(img, (800, 800))
                cv2.imshow("Sorting Dataset (M=Male, F=Female, S=Skip)", display_img)

                key = cv2.waitKey(0) & 0xFF

                if key == ord('m'):
                    shutil.copy(img_path, os.path.join(OUTPUT_DIR, "Male", f"real_male_{male_count:04d}.jpg"))
                    print(f"✅ Male saved: {male_count}")
                    male_count += 1
                elif key == ord('f'):
                    shutil.copy(img_path, os.path.join(OUTPUT_DIR, "Female", f"real_female_{female_count:04d}.jpg"))
                    print(f"✅ Female saved: {female_count}")
                    female_count += 1
                elif key == ord('s'):
                    print("⏭️ Skipped")
                    continue
                elif key == ord('q'):
                    return

    cv2.destroyAllWindows()
    print("\n🎉 Sorting complete! Files are categorized in 'Real_Images' folder.")


if __name__ == "__main__":
    recursive_sort()