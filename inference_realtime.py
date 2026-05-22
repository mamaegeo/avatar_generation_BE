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
import tempfile
import shutil

parser = argparse.ArgumentParser(description='Real-time streaming Wav2Lip inference')

parser.add_argument('--checkpoint_path', type=str, 
					help='Name of saved checkpoint to load weights from', required=True)

parser.add_argument('--face', type=str, 
					help='Filepath of video/image that contains faces to use', required=True)
parser.add_argument('--audio', type=str, 
					help='Filepath of video/audio file to use as raw audio source', required=True)
parser.add_argument('--output_dir', type=str, help='Directory to save streaming chunks', 
								default='streaming_chunks')

parser.add_argument('--static', type=bool, 
					help='If True, then use only first video frame for inference', default=False)
parser.add_argument('--fps', type=float, help='Can be specified only if input is a static image (default: 25)', 
					default=25., required=False)

parser.add_argument('--pads', nargs='+', type=int, default=[0, 10, 0, 0], 
					help='Padding (top, bottom, left, right). Please adjust to include chin at least')

parser.add_argument('--face_det_batch_size', type=int, 
					help='Batch size for face detection', default=16)
parser.add_argument('--wav2lip_batch_size', type=int, help='Batch size for Wav2Lip model(s) - smaller for real-time', default=32)

parser.add_argument('--chunk_duration', type=float, help='Duration of each output chunk in seconds', default=2.0)
parser.add_argument('--stream_delay', type=float, help='Delay between chunks in seconds (for real-time simulation)', default=0.5)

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

# Create output directory
os.makedirs(args.output_dir, exist_ok=True)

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

def datagen(frames, mels):
	img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

	if args.box[0] == -1:
		if not args.static:
			start = time.time()
			face_det_results = face_detect(frames) # BGR2RGB for CNN face detection
			print("⏱ Face detection time:", round(time.time() - start, 2), "seconds")
		else:
			start = time.time()
			face_det_results = face_detect([frames[0]])
			print("⏱ Static image face detection time:", round(time.time() - start, 2), "seconds")
	else:
		print('Using the specified bounding box instead of face detection...')
		y1, y2, x1, x2 = args.box
		face_det_results = [[f[y1: y2, x1:x2], (y1, y2, x1, x2)] for f in frames]

	for i, m in enumerate(mels):
		idx = 0 if args.static else i%len(frames)
		frame_to_save = frames[idx].copy()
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

def save_chunk_with_audio(frames, chunk_idx, fps, audio_file, start_time, duration):
	"""Save a video chunk with its corresponding audio segment"""
	chunk_path = os.path.join(args.output_dir, f'chunk_{chunk_idx:04d}.mp4')
	
	# Save video frames
	temp_video = os.path.join(args.output_dir, f'temp_chunk_{chunk_idx:04d}.avi')
	frame_h, frame_w = frames[0].shape[:-1]
	
	out = cv2.VideoWriter(temp_video, cv2.VideoWriter_fourcc(*'DIVX'), fps, (frame_w, frame_h))
	for frame in frames:
		out.write(frame)
	out.release()
	
	# Extract audio segment
	temp_audio = os.path.join(args.output_dir, f'temp_audio_{chunk_idx:04d}.wav')
	audio_start = start_time
	audio_end = start_time + duration
	
	# Extract audio segment using ffmpeg
	cmd = f'ffmpeg -y -i "{audio_file}" -ss {audio_start:.3f} -t {duration:.3f} -c copy "{temp_audio}"'
	subprocess.call(cmd, shell=True)
	
	# Combine video and audio
	cmd = f'ffmpeg -y -i "{temp_video}" -i "{temp_audio}" -c:v copy -c:a aac -shortest "{chunk_path}"'
	subprocess.call(cmd, shell=True)
	
	# Clean up temp files
	os.remove(temp_video)
	os.remove(temp_audio)
	
	print(f"✅ Chunk {chunk_idx} saved: {chunk_path} ({len(frames)} frames, {duration:.2f}s)")
	return chunk_path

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

	full_frames = full_frames[:len(mel_chunks)]

	# Calculate chunk size based on duration
	frames_per_chunk = int(args.chunk_duration * fps)
	print(f"📊 Processing {len(mel_chunks)} mel chunks in chunks of ~{frames_per_chunk} frames ({args.chunk_duration}s each)")

	# Load model once
	model = load_model(args.checkpoint_path)
	print("Model loaded")

	# Process in real-time chunks
	chunk_idx = 0
	current_chunk_frames = []
	current_chunk_start_time = 0.0
	
	gen = datagen(full_frames.copy(), mel_chunks)
	
	for i, (img_batch, mel_batch, frames, coords) in enumerate(tqdm(gen, 
											total=int(np.ceil(float(len(mel_chunks))/args.wav2lip_batch_size)))):
		
		img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
		mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

		with torch.no_grad():
			start = time.time()
			pred = model(mel_batch, img_batch)
			inference_time = time.time() - start
			print(f"⏱ Batch {i} inference: {round(inference_time, 2)}s")

		pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.
		
		# Process each frame in the batch
		for p, f, c in zip(pred, frames, coords):
			y1, y2, x1, x2 = c
			p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
			f[y1:y2, x1:x2] = p
			
			current_chunk_frames.append(f)
			
			# Check if we have enough frames for a chunk
			if len(current_chunk_frames) >= frames_per_chunk:
				# Calculate actual duration
				actual_duration = len(current_chunk_frames) / fps
				
				# Save chunk with audio
				chunk_path = save_chunk_with_audio(
					current_chunk_frames, 
					chunk_idx, 
					fps, 
					args.audio, 
					current_chunk_start_time, 
					actual_duration
				)
				
				# Simulate real-time streaming delay
				if args.stream_delay > 0:
					print(f"⏳ Streaming delay: {args.stream_delay}s...")
					time.sleep(args.stream_delay)
				
				# Reset for next chunk
				current_chunk_frames = []
				current_chunk_start_time += actual_duration
				chunk_idx += 1

	# Save remaining frames as final chunk
	if current_chunk_frames:
		actual_duration = len(current_chunk_frames) / fps
		chunk_path = save_chunk_with_audio(
			current_chunk_frames, 
			chunk_idx, 
			fps, 
			args.audio, 
			current_chunk_start_time, 
			actual_duration
		)
		chunk_idx += 1

	print(f"\n🎉 Real-time streaming complete! Generated {chunk_idx} chunks in {args.output_dir}/")
	print("📁 Each chunk contains video with synchronized audio")
	print("🚀 Ready for real-time streaming to clients!")

if __name__ == '__main__':
	main() 