import cv2
import time
import os
import sys
import numpy as np
import logging
import torch
import gc
import threading
import queue
from flask import Flask, render_template, request, Response, jsonify
from dotenv import load_dotenv
from ultralytics import YOLO
from etracker import EnhancedBagTracker, LineCounter
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
from collections import deque, defaultdict

# Helper functions for line crossing detection
def is_crossing_line(point, line):
    """Check if a point is on the line side"""
    x, y = point
    (x1, y1), (x2, y2) = line
    
    # Calculate line equation: ax + by + c = 0
    a = y2 - y1
    b = x1 - x2
    c = x2 * y1 - x1 * y2
    
    # Calculate the value of the line equation at the point
    value = a * x + b * y + c
    
    # Return the sign of the value (positive or negative)
    return 1 if value > 0 else -1

def calculate_direction(old_point, new_point, line_start, line_end):
    """Calculate the direction of movement relative to the line"""
    # Get the line vector
    line_vector = (line_end[0] - line_start[0], line_end[1] - line_start[1])
    
    # Get the movement vector
    movement_vector = (new_point[0] - old_point[0], new_point[1] - old_point[1])
    
    # Calculate the cross product for direction
    cross_product = line_vector[0] * movement_vector[1] - line_vector[1] * movement_vector[0]
    
    # Determine the direction based on the cross product
    return "IN" if cross_product > 0 else "OUT"

def parse_multi_line_config():
    """Parse multi-line configuration from environment variables"""
    lines = []
    directions = []
    colors = []
    
    # Parse multi-line coordinates
    multi_line_coords = os.getenv("MULTI_LINE_COORDS")
    if not multi_line_coords:
        logger.error("MULTI_LINE_COORDS not found in environment file!")
        return [], [], []
    
    for line_str in multi_line_coords.split(";"):
        try:
            x1, y1, x2, y2 = map(int, line_str.split(","))
            lines.append(((x1, y1), (x2, y2)))
        except ValueError:
            logger.warning(f"Invalid line coordinates: {line_str}")
    
    # Parse directions
    multi_directions = os.getenv("MULTI_COUNT_DIRECTIONS")
    if not multi_directions:
        logger.error("MULTI_COUNT_DIRECTIONS not found in environment file!")
        return [], [], []
    
    for direction in multi_directions.split(";"):
        directions.append(direction.strip())
    
    # Parse colors
    multi_colors = os.getenv("LINE_COLORS")
    if not multi_colors:
        logger.error("LINE_COLORS not found in environment file!")
        return [], [], []
    for color_str in multi_colors.split(";"):
        try:
            b, g, r = map(int, color_str.split(","))
            colors.append((b, g, r))
        except ValueError:
            logger.warning(f"Invalid color: {color_str}")
            colors.append((0, 0, 255))  # Default to red
    
    # Ensure all lists have the same length
    min_length = min(len(lines), len(directions), len(colors))
    lines = lines[:min_length]
    directions = directions[:min_length]
    colors = colors[:min_length]
    
    return lines, directions, colors

# Load environment variables
env_file = '.env_cam3'
print(f"Loading environment from: {env_file}")
load_dotenv(dotenv_path=env_file)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# Configuration from environment variables - Only cement bag model for optimization
CEMENT_MODEL_PATH = os.getenv("CEMENT_MODEL_PATH")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD"))
RTSP_URL = os.getenv("RTSP_URL")
CAMERA_ID = os.getenv("CAMERA_ID")
FRAME_SKIP = int(os.getenv("FRAME_SKIP"))  # Process every frame for camera streams
INFER_IMG_SIZE = int(os.getenv("INFER_IMG_SIZE", 320))  # Inference image size
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", 1))  # Maximum batch size

# Debug configuration
DEBUG_DETECTIONS = os.getenv("DEBUG_DETECTIONS", "false").lower() == "true"
if DEBUG_DETECTIONS:
    logger.info(f"[{CAMERA_ID}] Detection debugging enabled - detailed logs will be shown")
    logging.getLogger().setLevel(logging.DEBUG)

# Parse multi-line configuration
lines, line_directions, line_colors = parse_multi_line_config()
logger.info(f"Loaded {len(lines)} counting lines with enhanced tracker")

# Global variables for counting and tracking
bag_in = 0
bag_out = 0
counting_active = True
tracks_history = defaultdict(list)
track_movement_state = defaultdict(lambda: {'last_direction': None, 'counted': False})

# Spatial-temporal duplicate prevention
recent_counts = []  # List of (timestamp, position, direction) for recent counts
COUNT_COOLDOWN_SECONDS = 3.0  # Prevent counting same area within 3 seconds
SPATIAL_THRESHOLD = 100  # Minimum distance in pixels to consider different bags

# Multithreading optimization variables
frame_queue = queue.Queue(maxsize=3)  # Buffer for camera frames
detection_queue = queue.Queue(maxsize=3)  # Buffer for detection results
processing_lock = threading.Lock()
frame_buffer = deque(maxlen=10)  # Rolling buffer for frame history

# Thread pool for parallel processing
max_workers = min(4, mp.cpu_count())  # Fewer workers for camera streams
executor = ThreadPoolExecutor(max_workers=max_workers)

# Determine device (GPU if available, else CPU)
if torch.cuda.is_available():
    device = 'cuda'
    torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    free_mem, total_mem = torch.cuda.mem_get_info()
    logger.info(f'CUDA is available. Using GPU for inference. Free memory: {free_mem/1024**2:.1f}MB / {total_mem/1024**2:.1f}MB')
else:
    device = 'cpu'
    logger.info('CUDA is not available. Using CPU for inference.')

# Load only cement bag model for optimization
try:
    if not CEMENT_MODEL_PATH or not os.path.exists(CEMENT_MODEL_PATH):
        logger.error(f"CEMENT_MODEL_PATH is missing or invalid: {CEMENT_MODEL_PATH}")
        raise FileNotFoundError(f"CEMENT_MODEL_PATH is missing or invalid: {CEMENT_MODEL_PATH}")
    
    # Load model with same settings as working version
    model_cement = YOLO(CEMENT_MODEL_PATH)
    model_cement.to(device)
    
    # Force garbage collection after model loading
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    
    logger.info(f"Successfully loaded cement bag model: {CEMENT_MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise

# Initialize enhanced tracker with optimized parameters for cement bags
tracker = EnhancedBagTracker(
    iou_threshold=0.25,  # Lower for deformable bags
    max_missing=100,      # Hold track ID for 40 frames without detection
    min_hits=2,          # Confirm tracks faster
    max_age=50,          # Keep tracks alive longer for better persistence
    motion_threshold=60  # Allow more movement for bags
)

# Initialize line counter with counting lines
line_counter = LineCounter(lines)

# Track history for line counting
tracks_history = {}
max_history_length = 50  # Limit history to prevent memory growth

# Track movement direction for each object to prevent duplicate counting
track_movement_state = {}  # Format: {track_id: {'last_direction': 'IN'/'OUT', 'counted': True/False}}

# Initialize Flask app
app = Flask(__name__)

def create_test_frame():
    """Create a test frame to show when no camera is connected"""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(frame, f"Camera {CAMERA_ID} - Connecting...", (50, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(frame, "Enhanced Tracker Ready", (150, 280), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    ret, jpeg = cv2.imencode('.jpg', frame)
    return jpeg.tobytes() if ret else None

# Initialize latest_frame with test frame
latest_frame = create_test_frame()

# Optimized detection function for camera streams
def detect_objects_optimized(frame, frame_number):
    """Optimized detection function for parallel processing"""
    try:
        # Run YOLO detection with same parameters as working version
        results_cement = model_cement(frame, conf=CONF_THRESHOLD)
        
        # Process detections - simplified approach from working code
        detections = []
        if results_cement and len(results_cement) > 0:
            for result in results_cement:
                if result.boxes is not None:
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())  # Get actual class from YOLO
                        
                        # Calculate dimensions and aspect ratio for filtering
                        width = int(x2 - x1)
                        height = int(y2 - y1)
                        aspect_ratio = width / height if height > 0 else 0
                        
                        # Enhanced filtering to reduce false positives
                        # Only process class 0 (cement bag) detections with strict filtering
                        if (class_id == 0 and 
                            conf >= CONF_THRESHOLD and 
                            width >= 30 and height >= 30 and  # Minimum size
                            aspect_ratio >= 0.5 and aspect_ratio <= 2.0):  # Reasonable aspect ratio for bags
                            
                            # Add to valid detections
                            detections.append({
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': conf,
                                'class_id': class_id,
                                'width': width,
                                'height': height,
                                'aspect_ratio': aspect_ratio,
                                'frame_number': frame_number
                            })
                            
                            if DEBUG_DETECTIONS:
                                logger.info(f"Valid detection: class={class_id}, conf={conf:.2f}, "
                                           f"size={width}x{height}, ratio={aspect_ratio:.2f}")
                        elif DEBUG_DETECTIONS and class_id == 0 and conf >= 0.2:
                            # Log rejected detections for debugging
                            logger.info(f"Rejected detection: class={class_id}, conf={conf:.2f}, "
                                       f"size={width}x{height}, ratio={aspect_ratio:.2f}")
        
        return detections, frame_number
        
    except Exception as e:
        logger.error(f"Detection error on frame {frame_number}: {e}")
        return [], frame_number

# Threaded Video Capture class for RTSP streams
class VideoCaptureThread:
    def __init__(self, src, width=None, height=None):
        self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        # Set buffer size to 1 to reduce latency
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Set FPS to reasonable value
        self.cap.set(cv2.CAP_PROP_FPS, 15)
        if width and height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=2)
        self.running = True
        self.thread = threading.Thread(target=self._reader)
        self.thread.daemon = True
        self.thread.start()

    def _reader(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break
            # Always drop old frames to prevent buffer buildup
            while not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
            try:
                self.q.put(frame, timeout=0.1)
            except queue.Full:
                # Skip frame if queue is full
                pass

    def read(self):
        try:
            return True, self.q.get(timeout=1.0)
        except queue.Empty:
            return False, None

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        self.cap.release()

def frame_capture_thread():
    """Dedicated thread for frame capture to reduce latency"""
    global stream_up
    cap = None
    
    try:
        logger.info(f"[{CAMERA_ID}] Starting frame capture thread")
        cap = VideoCaptureThread(RTSP_URL, width=640, height=480)
        stream_up = True
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                logger.warning(f"[{CAMERA_ID}] Failed to read frame")
                time.sleep(0.1)
                continue
            
            # Add frame to queue for processing (non-blocking)
            try:
                frame_queue.put((frame.copy(), frame_count), block=False)
                frame_count += 1
            except queue.Full:
                # Skip frame if queue is full to maintain real-time performance
                pass
                
    except Exception as e:
        logger.error(f"[{CAMERA_ID}] Frame capture error: {e}")
        stream_up = False
    finally:
        if cap:
            cap.release()
        stream_up = False

def detection_processing_thread():
    """Dedicated thread for object detection processing"""
    global camera_confidence
    
    while True:
        try:
            # Get frame from queue
            frame, frame_number = frame_queue.get(timeout=1.0)
            
            # Submit detection task to thread pool
            future = executor.submit(detect_objects_optimized, frame, frame_number)
            
            # Get detection results
            detections, _ = future.result(timeout=0.5)  # 500ms timeout for camera
            
            # Add to detection queue for tracking
            try:
                detection_queue.put((detections, frame, frame_number), block=False)
            except queue.Full:
                # Skip if queue is full
                pass
                
        except queue.Empty:
            continue
        except Exception as e:
            logger.error(f"[{CAMERA_ID}] Detection processing error: {e}")
            time.sleep(0.1)

def tracking_and_counting_thread():
    """Dedicated thread for tracking and counting logic"""
    global bag_in, bag_out, camera_confidence, latest_frame
    
    fps_local = 0.0
    fps_start_time = time.time()
    fps_frame_count = 0
    cleanup_counter = 0
    
    while True:
        try:
            # Get detection results
            detections, frame, frame_number = detection_queue.get(timeout=1.0)
            
            start_time = time.time()
            
            # Convert detections to format expected by enhanced tracker
            tracker_detections = []
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                w, h = x2 - x1, y2 - y1
                tracker_detections.append((x1, y1, w, h, det['confidence']))
            
            # Update tracker with detections
            confirmed_tracks = tracker.update(tracker_detections, frame_number)
            
            # Update track history for line counting
            for track_id, bbox in confirmed_tracks.items():
                if track_id not in tracks_history:
                    tracks_history[track_id] = []
                
                # Get center point
                x, y, w, h = bbox
                center = (x + w // 2, y + h // 2)
                tracks_history[track_id].append(center)
                
                # Limit history length
                if len(tracks_history[track_id]) > max_history_length:
                    tracks_history[track_id] = tracks_history[track_id][-max_history_length:]
            
            # Direction-based counting logic for each track
            with processing_lock:
                for track_id, track_history in tracks_history.items():
                    if len(track_history) < 3:
                        continue  # Need at least 3 points for stable direction
                    
                    # Initialize movement state for new tracks
                    if track_id not in track_movement_state:
                        track_movement_state[track_id] = {'last_direction': None, 'counted': False}
                    
                    # Get current movement direction by checking line crossings
                    current_movement_direction = None
                    
                    # Check any line crossing to determine overall movement direction
                    for i, (line_start, line_end) in enumerate(lines):
                        if len(track_history) >= 2:
                            current_pos = track_history[-1]
                            previous_pos = track_history[-2]
                            
                            # Check if track crossed this line
                            current_side = is_crossing_line(current_pos, (line_start, line_end))
                            previous_side = is_crossing_line(previous_pos, (line_start, line_end))
                            
                            # Line crossing detected
                            if current_side != previous_side:
                                # Calculate movement direction relative to line
                                movement_direction = calculate_direction(previous_pos, current_pos, line_start, line_end)
                                line_direction = line_directions[i] if i < len(line_directions) else "left"
                                
                                # Dynamic counting logic based on env configuration
                                # This will work with any direction configuration in .env file
                                current_movement_direction = movement_direction  # Use actual movement direction
                                
                                # Log the movement for debugging
                                logger.debug(f"[{CAMERA_ID}] Track {track_id} crossed line {i+1}: {movement_direction} (line_direction: {line_direction})")
                                
                                break  # Found a crossing, use this direction
                    
                    # Spatial-temporal duplicate prevention
                    if current_movement_direction and counting_active:
                        track_state = track_movement_state[track_id]
                        current_time = time.time()
                        
                        # Get current position
                        if track_id in confirmed_tracks:
                            x, y, w, h = confirmed_tracks[track_id]
                            current_pos = (x + w // 2, y + h // 2)
                            
                            # Check for spatial-temporal duplicates
                            is_duplicate = False
                            for count_time, count_pos, count_dir in recent_counts:
                                # Remove old counts (older than cooldown period)
                                if current_time - count_time > COUNT_COOLDOWN_SECONDS:
                                    continue
                                    
                                # Check if same direction and close position
                                if (count_dir == current_movement_direction and
                                    abs(current_pos[0] - count_pos[0]) < SPATIAL_THRESHOLD and
                                    abs(current_pos[1] - count_pos[1]) < SPATIAL_THRESHOLD):
                                    is_duplicate = True
                                    logger.debug(f"[{CAMERA_ID}] Duplicate detected: Track {track_id} too close to recent count")
                                    break
                            
                            # Clean up old counts
                            recent_counts[:] = [(t, p, d) for t, p, d in recent_counts 
                                              if current_time - t <= COUNT_COOLDOWN_SECONDS]
                            
                            # Count only if not duplicate and direction changed
                            if (not is_duplicate and 
                                (track_state['last_direction'] != current_movement_direction or 
                                 track_state['last_direction'] is None)):
                                
                                if current_movement_direction == "IN":
                                    bag_in += 1
                                    logger.info(f"[{CAMERA_ID}] Bag IN (Track {track_id})! Total IN: {bag_in}")
                                elif current_movement_direction == "OUT":
                                    bag_out += 1
                                    logger.info(f"[{CAMERA_ID}] Bag OUT (Track {track_id})! Total OUT: {bag_out}")
                                
                                # Record this count to prevent duplicates
                                recent_counts.append((current_time, current_pos, current_movement_direction))
                                
                                # Update state
                                track_state['last_direction'] = current_movement_direction
                                track_state['counted'] = True
            
            # Calculate max confidence
            max_frame_confidence = 0.0
            for detection in detections:
                conf = detection['confidence']
                if conf > max_frame_confidence:
                    max_frame_confidence = conf
            
            camera_confidence = max_frame_confidence
            
            # Draw visualizations on frame
            frame_vis = frame.copy()
            
            # Draw detections
            for detection in detections:
                x1, y1, x2, y2 = detection['bbox']
                conf = detection['confidence']
                
                cv2.rectangle(frame_vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame_vis, f'Bag: {conf:.2f}', (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Draw confirmed tracks (without ID display)
            for track_id, bbox in confirmed_tracks.items():
                x, y, w, h = bbox
                center = (x + w // 2, y + h // 2)
                
                # Draw track center point only
                cv2.circle(frame_vis, center, 5, (255, 0, 255), -1)
            
            # Draw counting lines
            for i, (line_start, line_end) in enumerate(lines):
                line_color = line_colors[i] if i < len(line_colors) else (0, 0, 255)
                cv2.line(frame_vis, line_start, line_end, line_color, 1)
                
                # Add line number at top of line
                line_x = line_start[0]  # Use x-coordinate of line
                top_y = 20  # Position at top of frame
                cv2.putText(frame_vis, f"{i + 1}", (line_x - 5, top_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, line_color, 1)
                
                # Draw direction arrow at bottom of line
                direction = line_directions[i] if i < len(line_directions) else "left"
                bottom_x = line_start[0]
                bottom_y = line_end[1] - 10  # Near bottom of line
                arrow_length = 15  # Smaller arrow
                
                if direction == "left":
                    arrow_end = (bottom_x - arrow_length, bottom_y)
                elif direction == "right":
                    arrow_end = (bottom_x + arrow_length, bottom_y)
                elif direction == "up":
                    arrow_end = (bottom_x, bottom_y - arrow_length)
                else:  # down
                    arrow_end = (bottom_x, bottom_y + arrow_length)
                
                cv2.arrowedLine(frame_vis, (bottom_x, bottom_y), arrow_end, (0, 255, 255), 1)
            
            # Calculate FPS
            fps_frame_count += 1
            elapsed_time = time.time() - fps_start_time
            if elapsed_time > 1.0:  # Update FPS every second
                fps_local = fps_frame_count / elapsed_time
                fps_start_time = time.time()
                fps_frame_count = 0
            
            # Draw UI elements
            font_scale = 0.6
            thickness = 2
            
            cv2.putText(frame_vis, f"Bag In: {bag_in}", (10, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
            cv2.putText(frame_vis, f"Bag Out: {bag_out}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)
            cv2.putText(frame_vis, f"FPS: {fps_local:.2f}", (10, 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness)
            # cv2.putText(frame_vis, f"Tracks: {len(confirmed_tracks)}", (10, 140),
            #            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 0, 255), thickness)
            cv2.putText(frame_vis, f"Camera: {CAMERA_ID}", (10, 140),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
            
            # Encode frame for streaming
            ret, jpeg = cv2.imencode('.jpg', frame_vis)
            if ret:
                latest_frame = jpeg.tobytes()
            
            # Periodic cleanup
            cleanup_counter += 1
            if cleanup_counter % 100 == 0:
                if device == 'cuda':
                    torch.cuda.empty_cache()
                gc.collect()
                
        except queue.Empty:
            continue
        except Exception as e:
            logger.error(f"[{CAMERA_ID}] Tracking error: {e}")
            time.sleep(0.1)

def detection_loop():
    """Main detection loop - orchestrates multiple threads for optimal performance"""
    global stream_up
    
    logger.info(f"[{CAMERA_ID}] Starting optimized multithreaded detection system")
    
    # Start all processing threads
    threads = [
        threading.Thread(target=frame_capture_thread, daemon=True, name="FrameCapture"),
        threading.Thread(target=detection_processing_thread, daemon=True, name="Detection"),
        threading.Thread(target=tracking_and_counting_thread, daemon=True, name="Tracking")
    ]
    
    for thread in threads:
        thread.start()
    
    try:
        while True:
            # Check if all threads are alive
            alive_threads = [t for t in threads if t.is_alive()]
            if len(alive_threads) < len(threads):
                logger.warning(f"[{CAMERA_ID}] Some threads died, restarting...")
                break
            
            time.sleep(5)  # Check every 5 seconds
    except KeyboardInterrupt:
        logger.info(f"[{CAMERA_ID}] Shutting down detection system")
    except Exception as e:
        logger.error(f"[{CAMERA_ID}] Detection loop error: {e}")
    finally:
        stream_up = False
        executor.shutdown(wait=False)

# Flask routes
@app.route('/')
def home():
    return f"Welcome to the Cement Bag Detection Flask App! Camera ID: {CAMERA_ID}"

@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            if latest_frame is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
            else:
                time.sleep(0.1)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/bag_count')
def get_bag_count():
    global bag_in, bag_out
    return jsonify({
        'bag_in': bag_in,
        'bag_out': bag_out,
        'total': bag_in + bag_out
    })

@app.route('/counting')
def counting():
    global counting_active, bag_in, bag_out
    # Toggle counting with ?active=true/false
    active = request.args.get('active')
    if active is not None:
        counting_active = active.lower() == 'true'
    return jsonify({
        'counting_active': counting_active,
        'bag_in': bag_in,
        'bag_out': bag_out,
        'total_count': bag_in + bag_out,
        'camera_id': CAMERA_ID
    })

@app.route('/confidence')
def get_confidence():
    global camera_confidence
    return jsonify({'confidence': camera_confidence})

@app.route('/health')
def health():
    global stream_up
    status = "ok" if stream_up else "stream_error"
    return jsonify({"status": status, "camera_id": CAMERA_ID})

@app.route('/reset')
def reset():
    global bag_in, bag_out
    bag_in = 0
    bag_out = 0
    return jsonify({
        'message': 'Counters reset',
        'bag_in': bag_in,
        'bag_out': bag_out,
        'camera_id': CAMERA_ID
    })

@app.route('/reset_in')
def reset_in():
    global bag_in
    bag_in = 0
    return jsonify({
        'message': 'Bag IN counter reset',
        'bag_in': bag_in,
        'bag_out': bag_out,
        'camera_id': CAMERA_ID
    })

@app.route('/reset_out')
def reset_out():
    global bag_out
    bag_out = 0
    return jsonify({
        'message': 'Bag OUT counter reset',
        'bag_in': bag_in,
        'bag_out': bag_out,
        'camera_id': CAMERA_ID
    })

@app.route('/counting_lines')
def counting_lines():
    global counting_active
    action = request.args.get('action', '').lower()
    
    if action == 'enable':
        counting_active = True
        message = 'Counting lines enabled'
    elif action == 'disable':
        counting_active = False
        message = 'Counting lines disabled'
    elif action == 'toggle':
        counting_active = not counting_active
        message = f'Counting lines {"enabled" if counting_active else "disabled"}'
    else:
        message = 'Current counting lines status'
    
    return jsonify({
        'message': message,
        'counting_active': counting_active,
        'camera_id': CAMERA_ID
    })

@app.route('/status')
def status():
    global bag_in, bag_out, counting_active, stream_up, camera_confidence
    
    return jsonify({
        'camera_id': CAMERA_ID,
        'stream_status': 'online' if stream_up else 'offline',
        'counting_active': counting_active,
        'bag_in': bag_in,
        'bag_out': bag_out,
        'total_count': bag_in + bag_out,
        'confidence': camera_confidence,
        'timestamp': time.time()
    })

# Start detection loop in background thread
t = threading.Thread(target=detection_loop)
t.daemon = True
t.start()

if __name__ == "__main__":
    # Get port from environment variable or use default
    port = int(os.getenv("PORT", 8002))
    print(f"Starting optimized server on port {port}")
    logger.info(f"[{CAMERA_ID}] Enhanced tracker with multithreading optimization enabled")
    app.run(host="0.0.0.0", port=port)
