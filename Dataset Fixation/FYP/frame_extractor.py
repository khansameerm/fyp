import cv2
import os
import glob
import re

# --- 1. SMART SETTINGS ---
INPUT_VIDEOS_DIR = r"G:\Arsal fyp\Dataset Fixation\Generated_Fakes"
OUTPUT_BASE_DIR = r"G:\Arsal fyp\Dataset Fixation\Extracted_Frames"

# --- 2. NEW OPTIMIZATION PARAMETERS (For Bigger Dataset) ---
EXTRACT_EVERY_N_SECONDS = 1  # Ab har 1 second baad 1 image nikalegi (Pehle 3 tha)
MAX_DURATION_MINUTES = 15  # Shuru ke 15 minute process karega (Pehle 3 tha)


def process_all_videos():
    if not os.path.exists(OUTPUT_BASE_DIR):
        os.makedirs(OUTPUT_BASE_DIR)

    video_files = glob.glob(os.path.join(INPUT_VIDEOS_DIR, "*.mp4"))

    if len(video_files) == 0:
        print(f"⚠️ Koi video nahi mili is path par: {INPUT_VIDEOS_DIR}")
        return

    print(f"🎬 Total {len(video_files)} videos mili hain. Processing start ho rahi hai...\n")

    for video_path in video_files:
        raw_video_name = os.path.splitext(os.path.basename(video_path))[0]
        # Clean folder name (Windows safe)
        video_name = re.sub(r'[^a-zA-Z0-9_\- ]', '', raw_video_name).strip()

        video_output_folder = os.path.join(OUTPUT_BASE_DIR, video_name)
        if not os.path.exists(video_output_folder):
            os.makedirs(video_output_folder)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error opening video: {video_name}")
            continue

        fps = round(cap.get(cv2.CAP_PROP_FPS))
        if fps == 0:
            fps = 30

        # Nayi Calculation
        frame_skip_interval = fps * EXTRACT_EVERY_N_SECONDS
        max_frames_to_check = fps * 60 * MAX_DURATION_MINUTES

        frame_count = 0
        saved_count = 0

        print(f"⏳ Processing: {video_name} (FPS: {fps})")

        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame_count > max_frames_to_check:
                break

            if frame_count % frame_skip_interval == 0:
                frame_filename = os.path.join(video_output_folder, f"frame_{saved_count:04d}.jpg")
                cv2.imwrite(frame_filename, frame)
                saved_count += 1

            frame_count += 1

        cap.release()
        print(f"✅ Saved {saved_count} frames for '{video_name}'\n")

    print("🎉 All videos have been successfully processed!")


if __name__ == "__main__":
    process_all_videos()