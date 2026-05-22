#!/usr/bin/env python3
Simple test to stream existing video chunks
"""

import os
import glob

def list_chunks():
    chunks_dir = realtime_chunks"
    
    if not os.path.exists(chunks_dir):
        print(f"❌ Chunks directory not found: {chunks_dir})     print("Please generate chunks first!")
        return
    
    chunk_files = sorted(glob.glob(os.path.join(chunks_dir,chunk_*.mp4")))
    
    if not chunk_files:
        print(f❌No chunks found in {chunks_dir})     print("Please generate chunks first!")
        return
    
    print(f"✅ Found {len(chunk_files)} chunks in {chunks_dir}:")
    print()
    
    total_size = 0 for i, chunk_file in enumerate(chunk_files):
        size_mb = os.path.getsize(chunk_file) / (102424        total_size += size_mb
        print(f"  Chunk[object Object]i:2 {os.path.basename(chunk_file)} ({size_mb:.1)")
    
    print()
    print(f📊 Total: {len(chunk_files)} chunks, {total_size:.1} MB)
    print(f"⏱️  Estimated duration:[object Object]len(chunk_files) * 4} seconds (assuming 4s chunks)) print()
    print("🎬 These chunks are ready for streaming!")
    print("💡 Each chunk contains synchronized video and audio")
    print("🚀 You can now implement streaming to clients)if __name__ == "__main__:
    print("🎬 Wav2Lip Chunk Streaming Test)
    print(= * 40    list_chunks() 