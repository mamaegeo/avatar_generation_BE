#!/usr/bin/env python3
"""
Test script for Wav2Lip streaming inference
This demonstrates the streaming optimization with smaller chunks for faster initial output
"""

import subprocess
import sys
import os

def test_streaming_inference():
    """Test the streaming inference with optimized parameters"""
    
    # Test parameters for faster initial output
    chunk_size = 25  # Smaller chunks for faster initial output (2-3 seconds)
    
    print("🎬 Testing Wav2Lip Streaming Inference")
    print("=" * 50)
    print(f"📊 Chunk size: {chunk_size} frames (~{chunk_size/25:.1f} seconds per chunk)")
    print("🎯 Expected first output: 10-15 seconds")
    print("=" * 50)
    
    # Command with streaming optimization
    cmd = [
        "python", "inference_streaming.py",
        "--checkpoint_path", "checkpoints/wav2lip.pth",
        "--face", "media/images/female_img_test.png",
        "--audio", "media/audios/female_voice_test.wav",
        "--chunk_size", str(chunk_size),
        "--outfile", "results/result_streaming.mp4"
    ]
    
    print("🚀 Starting streaming inference...")
    print(f"Command: {' '.join(cmd)}")
    print("-" * 50)
    
    try:
        # Run the streaming inference (compatible with older Python versions)
        result = subprocess.run(cmd)
        
        if result.returncode == 0:
            print("\n✅ Streaming inference completed successfully!")
            print("📁 Check results/result_streaming.mp4 for the final video")
            print("📁 Check temp/streaming/ for individual chunks")
        else:
            print(f"\n❌ Streaming inference failed with return code: {result.returncode}")
            
    except Exception as e:
        print(f"\n❌ Error running streaming inference: {e}")

def compare_methods():
    """Compare traditional vs streaming methods"""
    print("\n📊 Performance Comparison")
    print("=" * 30)
    print("Traditional Method:")
    print("  - Waits for entire video to complete")
    print("  - First output: ~1-2 minutes")
    print("  - Memory usage: High (all frames in memory)")
    print()
    print("Streaming Method:")
    print("  - Outputs chunks as they're ready")
    print("  - First output: ~10-15 seconds")
    print("  - Memory usage: Lower (chunks only)")
    print("  - Better user experience")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        compare_methods()
    else:
        test_streaming_inference() 