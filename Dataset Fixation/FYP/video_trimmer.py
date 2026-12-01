import os
import glob
import subprocess
import re
import imageio_ffmpeg

# --- 1. SETTINGS ---
INPUT_DIR = r"G:\Arsal fyp\Dataset Fixation\Downloaded_Videos"
OUTPUT_DIR = r"G:\Arsal fyp\Dataset Fixation\Trimmed_Videos"
MAX_MINUTES = 9  # Har video ka sirf shuru ka 9 minute ka hissa katega


def fast_trim_videos():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    video_files = glob.glob(os.path.join(INPUT_DIR, "*.mp4"))

    if not video_files:
        print(f"⚠️ Koi video nahi mili is path par: {INPUT_DIR}")
        return

    # Direct FFmpeg engine ko access karna
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    print(f"🎬 Total {len(video_files)} videos mili hain.")
    print("🚀 Ultra-fast lossless trimming start ho rahi hai...\n")

    for video_path in video_files:
        raw_video_name = os.path.splitext(os.path.basename(video_path))[0]
        video_name = re.sub(r'[^a-zA-Z0-9_\- ]', '', raw_video_name).strip()
        output_path = os.path.join(OUTPUT_DIR, f"{video_name}_trimmed.mp4")

        if os.path.exists(output_path):
            print(f"⏭️ Skipping (already trimmed): {video_name}")
            continue

        print(f"✂️ Cutting: {video_name}")

        # FFmpeg command for instant stream copy (no re-encoding)
        command = [
            ffmpeg_path,
            "-y",  # overwrite output if exists
            "-i", video_path,  # input file
            "-t", str(MAX_MINUTES * 60),  # duration in seconds
            "-c", "copy",  # direct copy without quality loss
            output_path
        ]

        try:
            # Command ko run karna
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=True)
            print(f"✅ Saved in 1 second: {video_name}_trimmed.mp4\n")
        except subprocess.CalledProcessError as e:
            print(f"❌ Error processing {video_name}: {e}\n")

    print("🎉 Sab lambi aur choti videos successfully trim ho gayi hain!")


if __name__ == "__main__":
    fast_trim_videos()