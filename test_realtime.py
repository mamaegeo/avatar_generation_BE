#!/usr/bin/env python3
"""
Test script for real-time Wav2Lip streaming
This demonstrates how to generate video chunks progressively for live streaming
"""

import os
import subprocess
import time
import glob

def test_realtime_streaming():
    """Test the real-time streaming functionality"""
    
    print("🚀 Testing Real-time Wav2Lip Streaming")
    print("=" * 50)
    
    # Check if we have the required files
    checkpoint_path = "checkpoints/wav2lip_gan.pth"
    face_image = "sample_data/input_face.jpg"  # or any image with a face
    audio_file = "sample_data/input_audio.wav"  # or any audio file
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("Please download the checkpoint file first")
        return
    
    if not os.path.exists(face_image):
        print(f"❌ Face image not found: {face_image}")
        print("Please provide a valid image with a face")
        return
    
    if not os.path.exists(audio_file):
        print(f"❌ Audio file not found: {audio_file}")
        print("Please provide a valid audio file")
        return
    
    # Create output directory
    output_dir = "realtime_chunks"
    os.makedirs(output_dir, exist_ok=True)
    
    # Clean previous chunks
    for old_chunk in glob.glob(os.path.join(output_dir, "chunk_*.mp4")):
        os.remove(old_chunk)
    
    print(f"📁 Output directory: {output_dir}")
    print(f"🖼️  Face image: {face_image}")
    print(f"🎵 Audio file: {audio_file}")
    print()
    
    # Run real-time streaming
    cmd = [
        "python", "inference_realtime.py",
        "--checkpoint_path", checkpoint_path,
        "--face", face_image,
        "--audio", audio_file,
        "--output_dir", output_dir,
        "--static", "True",
        "--fps", "25",
        "--chunk_duration", "2.0",  # 2-second chunks
        "--stream_delay", "0.5",    # 0.5s delay between chunks (simulate real-time)
        "--wav2lip_batch_size", "16"  # Smaller batch size for faster processing
    ]
    
    print("🎬 Starting real-time streaming...")
    print("Command:", " ".join(cmd))
    print()
    
    start_time = time.time()
    
    try:
        # Run the streaming process
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Real-time streaming completed successfully!")
            
            # List generated chunks
            chunks = sorted(glob.glob(os.path.join(output_dir, "chunk_*.mp4")))
            print(f"\n📊 Generated {len(chunks)} video chunks:")
            
            total_duration = 0
            for i, chunk in enumerate(chunks):
                # Get file size
                size_mb = os.path.getsize(chunk) / (1024 * 1024)
                print(f"  Chunk {i:04d}: {os.path.basename(chunk)} ({size_mb:.1f} MB)")
                total_duration += 2.0  # Assuming 2s chunks
            
            print(f"\n⏱️  Total processing time: {time.time() - start_time:.2f} seconds")
            print(f"📹 Total video duration: {total_duration:.1f} seconds")
            print(f"🚀 Average processing speed: {total_duration / (time.time() - start_time):.2f}x real-time")
            
            # Show first chunk info
            if chunks:
                print(f"\n🎬 First chunk ready for streaming: {chunks[0]}")
                print("💡 Each chunk contains synchronized video and audio")
                print("🌐 Ready to stream to clients in real-time!")
                
        else:
            print("❌ Real-time streaming failed!")
            print("Error output:")
            print(result.stderr)
            
    except Exception as e:
        print(f"❌ Error running real-time streaming: {e}")

def show_streaming_info():
    """Show information about the streaming process"""
    print("\n📖 Real-time Streaming Information:")
    print("=" * 40)
    print("🎯 How it works:")
    print("  1. Audio is split into mel spectrogram chunks")
    print("  2. Video frames are processed in small batches (16-32 frames)")
    print("  3. Each batch generates lip-synced frames immediately")
    print("  4. Frames are grouped into time-based chunks (e.g., 2 seconds)")
    print("  5. Each chunk is saved as a complete video with audio")
    print("  6. Chunks are ready for immediate streaming to clients")
    print()
    print("⚡ Real-time benefits:")
    print("  • First chunk appears in ~10-15 seconds (vs waiting for full video)")
    print("  • Each subsequent chunk is generated progressively")
    print("  • Perfect for live streaming applications")
    print("  • Clients can start playing while more chunks are generated")
    print()
    print("🔧 Key parameters:")
    print("  • --chunk_duration: Length of each output chunk (default: 2.0s)")
    print("  • --wav2lip_batch_size: Processing batch size (default: 32)")
    print("  • --stream_delay: Delay between chunks (for simulation)")
    print()

if __name__ == "__main__":
    show_streaming_info()
    test_realtime_streaming() 