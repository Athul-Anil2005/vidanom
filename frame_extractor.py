import cv2
import os

def extract_frames(video_path, output_folder, fps=1):

    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(video_fps / fps)
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            frame_path = os.path.join(output_folder, f"frame_{saved_count:05d}.jpg")
            cv2.imwrite(frame_path, frame)
            saved_count += 1
            
        frame_count += 1
    
    cap.release()
    print(f"Extracted {saved_count} frames from {frame_count} total frames")
    return saved_count
if __name__ == "__main__":
    num_frames = extract_frames(
        video_path="sample_video.mp4",
        output_folder="frames",
        fps=1
    )
    print(f"\nTotal frames extracted: {num_frames}")


