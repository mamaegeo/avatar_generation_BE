import cv2
import glob
import os
import time

CHUNKS_DIR = "realtime_chunks"
CHUNK_PATTERN = "chunk_*.mp4"
POLL_INTERVAL = 1  # seconds

def play_video_chunk(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Failed to open {path}")
        return
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("Wav2Lip Streaming Test", frame)
        if cv2.waitKey(40) & 0xFF == ord('q'):
            break
    cap.release()

def main():
    print("Waiting for chunks to appear in", CHUNKS_DIR)
    played = set()
    start_time = time.time()
    while True:
        chunk_files = sorted(glob.glob(os.path.join(CHUNKS_DIR, CHUNK_PATTERN)))
        new_chunks = [f for f in chunk_files if f not in played]
        for chunk in new_chunks:
            print(f"Playing {os.path.basename(chunk)} (appeared at {time.time() - start_time:.1f}s)")
            play_video_chunk(chunk)
            played.add(chunk)
        if cv2.waitKey(int(POLL_INTERVAL * 1000)) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 