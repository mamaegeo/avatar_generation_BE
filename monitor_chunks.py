import glob
import os
import time

CHUNKS_DIR = "realtime_chunks"
CHUNK_PATTERN = "chunk_*.mp4"
POLL_INTERVAL = 1  # seconds

def main():
    print("Monitoring for chunks in", CHUNKS_DIR)
    print("Press Ctrl+C to stop")
    print("-" * 40)

    played = set()
    start_time = None

    try:
        while True:
            chunk_files = sorted(glob.glob(os.path.join(CHUNKS_DIR, CHUNK_PATTERN)))
            new_chunks = [f for f in chunk_files if f not in played]

            for chunk in new_chunks:
                if start_time is None:
                    start_time = time.time()
                chunk_time = time.time() - start_time
                size_mb = os.path.getsize(chunk) / (1024 * 1024)
                print("NEW CHUNK:", os.path.basename(chunk))
                print("   Appeared at: {:.1f}s".format(chunk_time))
                print("   Size: {:.1f} MB".format(size_mb))
                print("   Total chunks so far:", len(played) + 1)
                print("-" * 30)
                played.add(chunk)

            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        print("\nMonitoring stopped")
        print("Total chunks found:", len(played))
        if played and start_time is not None:
            total_time = time.time() - start_time
            print("Total monitoring time: {:.1f}s".format(total_time))

if __name__ == "__main__":
    main()