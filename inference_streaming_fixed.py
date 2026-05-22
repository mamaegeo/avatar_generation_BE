from os import listdir, path
import numpy as np
import scipy, cv2, os, sys, argparse, audio
import json, subprocess, random, string
from tqdm import tqdm
from glob import glob
import torch, face_detection
from models import Wav2Lip
import platform
import time
import threading
import queue


parser = argparse.ArgumentParser(description='Fixed streaming inference code to lip-sync videos using Wav2Lip models')

parser.add_argument('--checkpoint_path', type=str, 
					help='Name of saved checkpoint to load weights from', required=True)

parser.add_argument('--face', type=str, 
					help='Filepath of video/image that contains faces to use', required=True)
parser.add_argument('--audio', type=str, 
					help='Filepath of video/audio file to use as raw audio source', required=True)
parser.add_argument('--outfile', type=str, help='Video path to save result. See default for an e.g.', 
								default='results/result_streaming.mp4')

parser.add_argument('--static', type=bool, 
					help='If True, then use only first video frame for inference', default=False)
parser.add_argument('--fps', type=float, help='Can be specified only if input is a static image (default: 25)', 
					default=25., required=False)

parser.add_argument('--pads', nargs='+', type=int, default=[0, 10, 0, 0], 
					help='Padding (top, bottom, left, right). Please adjust to include chin at least')

parser.add_argument('--face_det_batch_size', type=int, 
					help='Batch size for face detection', default=16)
parser.add_argument('--wav2lip_batch_size', type=int, help='Batch size for Wav2Lip model(s)', default=128)

# New streaming parameters
parser.add_argument('--chunk_size', type=int, help='Number of frames per streaming chunk (default: 50)', default=50)
parser.add_argument('--streaming_output', type=str, help='Directory for streaming output chunks', default='temp/streaming')

parser.add_argument('--resize_factor', default=1, type=int, 
			help='Reduce the resolution by this factor. Sometimes, best results are obtained at 480p or 720p')

parser.add_argument('--crop', nargs='+', type=int, default=[0, -1, 0, -1], 
					help='Crop video to a smaller region (top, bottom, left, right). Applied after resize_factor and rotate arg. ' 
					'Useful if multiple face present. -1 implies the value will be auto-inferred based on height, width')

parser.add_argument('--box', nargs='+', type=int, default=[-1, -1, -1, -1], 
					help='Specify a constant bounding box for the face. Use only as a last resort if the face is not detected.'
					'Also, might work only if the face is not moving around much. Syntax: (top, bottom, left, right).')

parser.add_argument('--rotate', default=False, action='store_true',
					help='Sometimes videos taken from a phone can be flipped 90deg. If true, will flip video right by 90deg.'
					'Use if you get a flipped result, despite feeding a normal looking video')

parser.add_argument('--nosmooth', default=False, action='store_true',
					help='Prevent smoothing face detections over a short temporal window')

args = parser.parse_args()
args.img_size = 96

if os.path.isfile(args.face) and args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
	args.static = True

# Create streaming output directory with absolute path
args.streaming_output = os.path.abspath(args.streaming_output)
os.makedirs(args.streaming_output, exist_ok=True)
print(f"📁 Streaming output directory: {args.streaming_output}")

def get_smoothened_boxes(boxes, T):
	for i in range(len(boxes)):
		if i + T > len(boxes):
			window = boxes[len(boxes) - T:]
		else:
			window = boxes[i : i + T]
		boxes[i] = np.mean(window, axis=0)
	return boxes

def face_detect(images):
	detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D, 
											flip_input=False, device=device)

	batch_size = args.face_det_batch_size
	
	while 1:
		predictions = []
		try:
			for i in tqdm(range(0, len(images), batch_size)):
				predictions.extend(detector.get_detections_for_batch(np.array(images[i:i + batch_size])))
		except RuntimeError:
			if batch_size == 1: 
				raise RuntimeError('Image too big to run face detection on GPU. Please use the --resize_factor argument')
			batch_size //= 2
			print('Recovering from OOM error; New batch size: {}'.format(batch_size))
			continue
		break

	results = []
	pady1, pady2, padx1, padx2 = args.pads
	for rect, image in zip(predictions, images):
		if rect is None:
			cv2.imwrite('temp/faulty_frame.jpg', image) # check this frame where the face was not detected.
			raise ValueError('Face not detected! Ensure the video contains a face in all the frames.')

		y1 = max(0, rect[1] - pady1)
		y2 = min(image.shape[0], rect[3] + pady2)
		x1 = max(0, rect[0] - padx1)
		x2 = min(image.shape[1], rect[2] + padx2)
		
		results.append([x1, y1, x2, y2])

	boxes = np.array(results)
	if not args.nosmooth: boxes = get_smoothened_boxes(boxes, T=5)
	results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]

	del detector
	return results 

def datagen_chunk(frames, mels, start_idx, end_idx):
	"""Generate data for a specific chunk of frames"""
	img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

	# Get face detection results for this chunk
	chunk_frames = frames[start_idx:end_idx]
	if args.box[0] == -1:
		if not args.static:
			face_det_results = face_detect(chunk_frames)
		else:
			face_det_results = face_detect([frames[0]])
	else:
		print('Using the specified bounding box instead of face detection...')
		y1, y2, x1, x2 = args.box
		face_det_results = [[f[y1: y2, x1:x2], (y1, y2, x1, x2)] for f in chunk_frames]

	chunk_mels = mels[start_idx:end_idx]
	
	for i, m in enumerate(chunk_mels):
		idx = 0 if args.static else i
		frame_to_save = chunk_frames[idx].copy()
		face, coords = face_det_results[idx].copy()

		face = cv2.resize(face, (args.img_size, args.img_size))
			
		img_batch.append(face)
		mel_batch.append(m)
		frame_batch.append(frame_to_save)
		coords_batch.append(coords)

		if len(img_batch) >= args.wav2lip_batch_size:
			img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

			img_masked = img_batch.copy()
			img_masked[:, args.img_size//2:] = 0

			img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
			mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

			yield img_batch, mel_batch, frame_batch, coords_batch
			img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

	if len(img_batch) > 0:
		img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

		img_masked = img_batch.copy()
		img_masked[:, args.img_size//2:] = 0

		img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
		mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

		yield img_batch, mel_batch, frame_batch, coords_batch

def process_chunk(chunk_id, frames, mels, start_idx, end_idx, model, fps, frame_h, frame_w):
	"""Process a single chunk and save it as a video file"""
	chunk_filename = os.path.join(args.streaming_output, f"chunk_{chunk_id:04d}.mp4")
	chunk_avi = os.path.join(args.streaming_output, f"chunk_{chunk_id:04d}.avi")
	
	print(f"🎬 Processing chunk {chunk_id}: frames {start_idx}-{end_idx-1}")
	
	# Create video writer for this chunk
	out = cv2.VideoWriter(chunk_avi, 
							cv2.VideoWriter_fourcc(*'DIVX'), fps, (frame_w, frame_h))
	
	gen = datagen_chunk(frames, mels, start_idx, end_idx)
	
	for img_batch, mel_batch, frames_batch, coords_batch in gen:
		img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
		mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

		with torch.no_grad():
			start = time.time()
			pred = model(mel_batch, img_batch)
			print(f"⏱ Chunk {chunk_id} batch inference time: {round(time.time() - start, 2)} seconds")

		pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.
		
		for p, f, c in zip(pred, frames_batch, coords_batch):
			y1, y2, x1, x2 = c
			p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
			f[y1:y2, x1:x2] = p
			out.write(f)

	out.release()
	
	# Convert to MP4 for better compatibility
	print(f"🔄 Converting chunk {chunk_id} to MP4...")
	command = f'ffmpeg -y -i "{chunk_avi}" -c:v libx264 -preset fast "{chunk_filename}"'
	subprocess.call(command, shell=platform.system() != 'Windows')
	
	# Clean up AVI file
	if os.path.exists(chunk_avi):
		os.remove(chunk_avi)
	
	# Verify the chunk was created
	if os.path.exists(chunk_filename):
		file_size = os.path.getsize(chunk_filename)
		print(f"✅ Chunk {chunk_id} completed: {chunk_filename} ({file_size} bytes)")
		return chunk_filename
	else:
		print(f"❌ Error: Chunk {chunk_id} file not created!")
		return None

def concatenate_chunks(chunk_files, output_file):
	"""Concatenate all chunk files into final video"""
	if not chunk_files:
		print("❌ No chunk files to concatenate!")
		return False
	
	# Filter out None values
	valid_chunks = [f for f in chunk_files if f is not None]
	if not valid_chunks:
		print("❌ No valid chunk files found!")
		return False
	
	print(f"🔗 Concatenating {len(valid_chunks)} chunks...")
	
	# Create file list for FFmpeg
	list_file = os.path.join(args.streaming_output, "filelist.txt")
	with open(list_file, 'w') as f:
		for chunk_file in valid_chunks:
			f.write(f"file '{chunk_file}'\n")
	
	# Concatenate using FFmpeg
	command = f'ffmpeg -y -f concat -safe 0 -i "{list_file}" -c copy "{output_file}"'
	result = subprocess.call(command, shell=platform.system() != 'Windows')
	
	# Clean up
	if os.path.exists(list_file):
		os.remove(list_file)
	
	if result == 0:
		print(f"✅ Concatenation successful: {output_file}")
		return True
	else:
		print(f"❌ Concatenation failed!")
		return False

mel_step_size = 16
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using {} for inference.'.format(device))

def _load(checkpoint_path):
	if device == 'cuda':
		checkpoint = torch.load(checkpoint_path)
	else:
		checkpoint = torch.load(checkpoint_path,
								map_location=lambda storage, loc: storage)
	return checkpoint

def load_model(path):
	model = Wav2Lip()
	print("Load checkpoint from: {}".format(path))
	checkpoint = _load(path)
	s = checkpoint["state_dict"]
	new_s = {}
	for k, v in s.items():
		new_s[k.replace('module.', '')] = v
	model.load_state_dict(new_s)

	model = model.to(device)
	return model.eval()

def main():
	if not os.path.isfile(args.face):
		raise ValueError('--face argument must be a valid path to video/image file')

	elif args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
		frame = cv2.imread(args.face)
		if args.resize_factor > 1:
			frame = cv2.resize(frame, (frame.shape[1] // args.resize_factor, frame.shape[0] // args.resize_factor))
		full_frames = [frame]
		fps = args.fps
	else:
		video_stream = cv2.VideoCapture(args.face)
		fps = video_stream.get(cv2.CAP_PROP_FPS)

		print('Reading video frames...')

		full_frames = []
		while 1:
			still_reading, frame = video_stream.read()
			if not still_reading:
				video_stream.release()
				break
			if args.resize_factor > 1:
				frame = cv2.resize(frame, (frame.shape[1]//args.resize_factor, frame.shape[0]//args.resize_factor))

			if args.rotate:
				frame = cv2.rotate(frame, cv2.cv2.ROTATE_90_CLOCKWISE)

			y1, y2, x1, x2 = args.crop
			if x2 == -1: x2 = frame.shape[1]
			if y2 == -1: y2 = frame.shape[0]

			frame = frame[y1:y2, x1:x2]

			full_frames.append(frame)

	print ("Number of frames available for inference: "+str(len(full_frames)))

	if not args.audio.endswith('.wav'):
		print('Extracting raw audio...')
		command = 'ffmpeg -y -i {} -strict -2 {}'.format(args.audio, 'temp/temp.wav')

		subprocess.call(command, shell=True)
		args.audio = 'temp/temp.wav'

	wav = audio.load_wav(args.audio, 16000)
	mel = audio.melspectrogram(wav)
	print(mel.shape)

	if np.isnan(mel.reshape(-1)).sum() > 0:
		raise ValueError('Mel contains nan! Using a TTS voice? Add a small epsilon noise to the wav file and try again')

	mel_chunks = []
	mel_idx_multiplier = 80./fps 
	i = 0
	while 1:
		start_idx = int(i * mel_idx_multiplier)
		if start_idx + mel_step_size > len(mel[0]):
			mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
			break
		mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
		i += 1

	print("Length of mel chunks: {}".format(len(mel_chunks)))

	# For static images, create multiple frames from the single image
	if args.static:
		# Repeat the single frame for each mel chunk to create a video
		full_frames = [full_frames[0]] * len(mel_chunks)
		print(f"🖼️ Static image mode: Creating {len(full_frames)} frames from single image")

	full_frames = full_frames[:len(mel_chunks)]

	# Load model once
	model = load_model(args.checkpoint_path)
	print("Model loaded")

	frame_h, frame_w = full_frames[0].shape[:-1]
	
	# Calculate chunk boundaries based on mel chunks, not frames
	total_mel_chunks = len(mel_chunks)
	chunk_size = min(args.chunk_size, total_mel_chunks)
	num_chunks = (total_mel_chunks + chunk_size - 1) // chunk_size
	
	print(f"🎬 Streaming mode: Processing {total_mel_chunks} mel chunks in {num_chunks} video chunks of ~{chunk_size} mel chunks each")
	print(f"📁 Chunks will be saved to: {args.streaming_output}")
	
	chunk_files = []
	
	# Process chunks sequentially (can be parallelized later)
	for chunk_id in range(num_chunks):
		start_idx = chunk_id * chunk_size
		end_idx = min((chunk_id + 1) * chunk_size, total_mel_chunks)
		
		print(f"\n🔄 Processing chunk {chunk_id + 1}/{num_chunks} (mel chunks {start_idx}-{end_idx-1})")
		
		chunk_start_time = time.time()
		chunk_file = process_chunk(chunk_id, full_frames, mel_chunks, start_idx, end_idx, model, fps, frame_h, frame_w)
		chunk_files.append(chunk_file)
		
		chunk_time = time.time() - chunk_start_time
		print(f"⏱ Chunk {chunk_id + 1} completed in {round(chunk_time, 2)} seconds")
		
		# Show progress and estimated time remaining
		progress = (chunk_id + 1) / num_chunks * 100
		avg_time_per_chunk = chunk_time
		remaining_chunks = num_chunks - chunk_id - 1
		eta = avg_time_per_chunk * remaining_chunks
		
		print(f"📊 Progress: {progress:.1f}% | ETA: {eta:.1f} seconds")
		
		# If this is the first chunk, notify user that initial output is ready
		if chunk_id == 0 and chunk_file:
			print(f"🎉 First chunk ready! You can preview: {chunk_file}")
	
	# Concatenate all chunks
	print(f"\n🔗 Concatenating {len(chunk_files)} chunks into final video...")
	if concatenate_chunks(chunk_files, args.outfile):
		# Add audio to final video
		print("🎵 Adding audio to final video...")
		final_with_audio = args.outfile.replace('.mp4', '_with_audio.mp4')
		command = f'ffmpeg -y -i "{args.outfile}" -i "{args.audio}" -strict -2 -q:v 1 "{final_with_audio}"'
		subprocess.call(command, shell=platform.system() != 'Windows')
		
		# Replace original output with audio version
		if os.path.exists(final_with_audio):
			os.rename(final_with_audio, args.outfile)
			print(f"✅ Streaming inference completed! Final video: {args.outfile}")
		else:
			print(f"❌ Failed to add audio to final video")
	else:
		print(f"❌ Failed to concatenate chunks")

if __name__ == '__main__':
	main() 