import cv2
import time
from ultralytics import YOLO
from flask import Flask, jsonify, Response, request
import threading
import os
import sys
from dotenv import load_dotenv
import logging
import torch
import queue
import gc
import numpy as np
from tracker import Tracker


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


def get_color_group_key(color):
    """Create a unique key for color group (ignoring direction)"""
    return f"{color[0]}_{color[1]}_{color[2]}"


def get_color_direction_key(color, direction):
    """Create a unique key for color-direction combination (legacy function)"""
    return f"{color[0]}_{color[1]}_{color[2]}_{direction}"


# Determine which .env file to use
env_file = '.env_cam6'  # Default for camera 3

# Load environment variables from specified .env file
print(f"Loading environment from: {env_file}")
load_dotenv(dotenv_path=env_file)

# ✅ Models
CEMENT_MODEL_PATH = os.getenv("CEMENT_MODEL_PATH")
FLEET_MODEL_PATH = os.getenv("FLEET_MODEL_PATH")

RTSP_URL = os.getenv("RTSP_URL")
CAMERA_ID = os.getenv("CAMERA_ID")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", 0.2))

# Parse multiple line coordinates from env (format: x1,y1,x2,y2;x1,y1,x2,y2;...)
multi_line_coords_str = os.getenv("MULTI_LINE_COORDS", "0,200,640,200")
try:
    lines = []
    for line_str in multi_line_coords_str.split(";"):
        x1, y1, x2, y2 = map(int, line_str.split(","))
        lines.append(((x1, y1), (x2, y2)))
except Exception as e:
    raise ValueError(f"Invalid MULTI_LINE_COORDS in .env: {multi_line_coords_str}")

# Parse counting directions from env (one per line)
multi_directions_str = os.getenv("MULTI_COUNT_DIRECTIONS", "left")
try:
    count_directions = []
    for direction in multi_directions_str.split(";"):
        direction = direction.strip().lower()
        if direction not in ["left", "right", "up", "down"]:
            print(f"Invalid direction: {direction}. Using 'left' as default.")
            direction = "left"
        count_directions.append(direction)
except Exception as e:
    print(f"Invalid MULTI_COUNT_DIRECTIONS in .env: {multi_directions_str}")
    count_directions = ["left"]

# Ensure we have directions for all lines
while len(count_directions) < len(lines):
    count_directions.append("left")  # Default to left for missing directions

# Parse line colors from env (format: b,g,r;b,g,r;...)
line_colors_str = os.getenv("LINE_COLORS", "0,0,255")
try:
    line_colors = []
    for color_str in line_colors_str.split(";"):
        b, g, r = map(int, color_str.split(","))
        line_colors.append((b, g, r))
except Exception as e:
    print(f"Invalid LINE_COLORS in .env: {line_colors_str}. Using default colors.")
    line_colors = [(0, 0, 255)]  # Default to red

# Ensure we have colors for all lines
while len(line_colors) < len(lines):
    line_colors.append((0, 0, 255))  # Default to red for missing colors

# Separate counters for directional tracking
# bag_in = 0
# bag_out = 0
object_tracks = {}
# Track which objects have crossed which color-direction groups to prevent double counting
# crossed_groups = {}  # Format: {object_id_color_direction: timestamp}

# print(f"Loaded {len(lines)} counting lines with colors and directions:")
# for i, (line, color, direction) in enumerate(zip(lines, line_colors, count_directions)):
#     print(f"  Line {i + 1}: {line[0]} to {line[1]}, Color: {color}, Direction: {direction}")

camera_confidence = 0.0
latest_frame = None

stream_up = False
# counting_active = True

# Performance monitoring variables
performance_stats = {
    'last_frame_time': 0.0,
    'last_detection_speed': 0.0,
    'avg_fps': 0.0
}
FPS_SMOOTHING = 0.9  # Smoothing factor for FPS calculation (0.9 = 90% previous value, 10% new value)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# Determine device (GPU if available, else CPU)
if torch.cuda.is_available():
    device = 'cuda'
    # Set memory management options
    torch.cuda.empty_cache()
    # Enable memory efficient features
    torch.backends.cudnn.benchmark = True
    # Log available GPU memory
    free_mem, total_mem = torch.cuda.mem_get_info()
    logger.info(
        f'CUDA is available. Using GPU for inference. Free memory: {free_mem / 1024 ** 2:.1f}MB / {total_mem / 1024 ** 2:.1f}MB')
else:
    device = 'cpu'
    logger.info('CUDA is not available. Using CPU for inference.')

# ✅ Load models separately
# Load models with error handling
try:
    if not CEMENT_MODEL_PATH or not os.path.exists(CEMENT_MODEL_PATH):
        logger.error(f"CEMENT_MODEL_PATH is missing or invalid: {CEMENT_MODEL_PATH}")
        raise FileNotFoundError(f"CEMENT_MODEL_PATH is missing or invalid: {CEMENT_MODEL_PATH}")
    # Load model with memory-efficient settings
    model_cement = YOLO(CEMENT_MODEL_PATH)
    model_cement.to(device)
    # Force garbage collection after model loading
    import gc

    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
except Exception as e:
    logger.error(f"Failed to load cement model: {e}")
    raise

try:
    if not FLEET_MODEL_PATH or not os.path.exists(FLEET_MODEL_PATH):
        logger.error(f"FLEET_MODEL_PATH is missing or invalid: {FLEET_MODEL_PATH}")
        raise FileNotFoundError(f"FLEET_MODEL_PATH is missing or invalid: {FLEET_MODEL_PATH}")
    # Load model with memory-efficient settings
    model_fleet = YOLO(FLEET_MODEL_PATH)
    model_fleet.to(device)
    # Force garbage collection after model loading
    import gc

    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
except Exception as e:
    logger.error(f"Failed to load fleet model: {e}")
    raise

app = Flask(__name__)


@app.route('/')
def home():
    return f"Welcome to the Cement Bag Detection Flask App! Camera ID: {CAMERA_ID}"


@app.route('/bag_count')
def get_bag_count():
    # Counting disabled - returning default values
    return jsonify({
        'bag_in': 0,
        'bag_out': 0,
        'total': 0
    })


@app.route('/confidence')
def get_confidence():
    global camera_confidence
    return jsonify({'confidence': camera_confidence})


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


@app.route('/health')
def health():
    global stream_up
    status = "ok" if stream_up else "stream_error"
    return jsonify({"status": status, "camera_id": CAMERA_ID})


@app.route('/counting')
def counting():
    # Counting disabled - returning default values
    # Toggle counting with ?active=true/false (ignored)
    active = request.args.get('active')
    return jsonify({
        'counting_active': False,
        'bag_in': 0,
        'bag_out': 0,
        'total_count': 0,
        'camera_id': CAMERA_ID
    })


@app.route('/performance')
def performance():
    # Add timestamp to performance stats
    stats = performance_stats.copy()
    stats['timestamp'] = time.time()
    return jsonify(stats)


# --- Daily Summary API (In-Memory) ---
import requests
from datetime import datetime, timedelta

# Camera configuration for daily summary
CAMERA_CONFIGS = {
    'cam1': {'port': 8000, 'name': 'Camera 1', 'location': 'Entry Point 1'},
    'cam2': {'port': 8001, 'name': 'Camera 2', 'location': 'Entry Point 2'},
    'cam3': {'port': 8002, 'name': 'Camera 3', 'location': 'Entry Point 3'},
    'cam4': {'port': 8003, 'name': 'Camera 4', 'location': 'Entry Point 4'},
    'cam5': {'port': 8004, 'name': 'Camera 5', 'location': 'Entry Point 5'},
    'cam6': {'port': 8005, 'name': 'Camera 6 (This Camera)', 'location': 'Entry Point 6'},
    'cam7': {'port': 5001, 'name': 'Camera 7', 'location': 'Entry Point 7'},
    'transship': {'port': 5002, 'name': 'Transhipment', 'location': 'Transhipment Area'}
}

# BASE_URL will be determined dynamically from the request

def get_camera_data(camera_id, base_url):
    """Fetch current bag count data from a specific camera"""
    try:
        # If it's this camera (cam6), return local data
        if camera_id == 'cam6':
            return {
                'bags_in': bag_in,
                'bags_out': bag_out,
                'total_bags': bag_in + bag_out,
                'counting_active': counting_active,
                'status': 'online'
            }
        
        # For other cameras, make HTTP request using dynamic base URL
        url = f"{base_url}/{camera_id}/counting"
        logger.info(f"Fetching data from {camera_id}: {url}")
        
        response = requests.get(url, timeout=5)
        logger.info(f"Response from {camera_id}: Status {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            logger.info(f"Data from {camera_id}: {data}")
            return {
                'bags_in': data.get('bag_in', 0),
                'bags_out': data.get('bag_out', 0),
                'total_bags': data.get('total_count', 0),
                'counting_active': data.get('counting_active', False),
                'status': 'online'
            }
        else:
            logger.error(f"Camera {camera_id} returned HTTP {response.status_code}")
            logger.error(f"Response headers: {dict(response.headers)}")
            logger.error(f"Response text: {response.text[:500]}")
            return {'status': 'error', 'bags_in': 0, 'bags_out': 0, 'total_bags': 0, 'counting_active': False}
            
    except requests.exceptions.Timeout:
        logger.error(f"Timeout when fetching data from {camera_id}")
        return {'status': 'offline', 'bags_in': 0, 'bags_out': 0, 'total_bags': 0, 'counting_active': False}
    except requests.exceptions.ConnectionError:
        logger.error(f"Connection error when fetching data from {camera_id}")
        return {'status': 'offline', 'bags_in': 0, 'bags_out': 0, 'total_bags': 0, 'counting_active': False}
    except requests.exceptions.RequestException as e:
        logger.error(f"Request exception for {camera_id}: {e}")
        return {'status': 'offline', 'bags_in': 0, 'bags_out': 0, 'total_bags': 0, 'counting_active': False}
    except Exception as e:
        logger.error(f"Unexpected error for {camera_id}: {e}")
        return {'status': 'error', 'bags_in': 0, 'bags_out': 0, 'total_bags': 0, 'counting_active': False}

def collect_all_camera_data(base_url):
    """Collect data from all cameras"""
    all_data = {}
    
    for camera_id, config in CAMERA_CONFIGS.items():
        camera_data = get_camera_data(camera_id, base_url)
        all_data[camera_id] = {
            'name': config['name'],
            'location': config['location'],
            'data': camera_data
        }
    
    return all_data

@app.route('/cam6/api/daily_summary')
def get_daily_summary():
    """Get current daily summary from all cameras (live data)"""
    try:
        # Construct base URL dynamically from the request
        scheme = request.scheme  # http or https
        host = request.host      # domain:port or IP:port
        base_url = f"{scheme}://{host}"
        
        all_camera_data = collect_all_camera_data(base_url)
        
        summary_data = []
        total_in = 0
        total_out = 0
        total_bags = 0
        online_cameras = 0
        
        for camera_id, camera_info in all_camera_data.items():
            data = camera_info['data']
            
            camera_summary = {
                'camera_id': camera_id,
                'camera_name': camera_info['name'],
                'location': camera_info['location'],
                'bags_in': data['bags_in'],
                'bags_out': data['bags_out'],
                'total_bags': data['total_bags'],
                'counting_active': data.get('counting_active', False),
                'status': data['status'],
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            summary_data.append(camera_summary)
            
            if data['status'] == 'online':
                online_cameras += 1
                total_in += data['bags_in']
                total_out += data['bags_out']
                total_bags += data['total_bags']
        
        return jsonify({
            'date': datetime.now().strftime('%Y-%m-%d'),
            'timestamp': datetime.now().isoformat(),
            'cameras': summary_data,
            'totals': {
                'total_bags_in': total_in,
                'total_bags_out': total_out,
                'total_bags': total_bags
            },
            'system_status': {
                'total_cameras': len(CAMERA_CONFIGS),
                'online_cameras': online_cameras,
                'offline_cameras': len(CAMERA_CONFIGS) - online_cameras
            }
        })
        
    except Exception as e:
        logger.error(f"Error in daily summary: {e}")
        return jsonify({'error': 'Failed to collect camera data'}), 500

@app.route('/cam6/api/live_status')
def get_live_status():
    """Get current live status from all cameras"""
    try:
        # Construct base URL dynamically from the request
        scheme = request.scheme  # http or https
        host = request.host      # domain:port or IP:port
        base_url = f"{scheme}://{host}"
        
        all_camera_data = collect_all_camera_data(base_url)
        
        live_data = []
        for camera_id, camera_info in all_camera_data.items():
            live_data.append({
                'camera_id': camera_id,
                'camera_name': camera_info['name'],
                'location': camera_info['location'],
                'status': camera_info['data']['status'],
                'bags_in': camera_info['data']['bags_in'],
                'bags_out': camera_info['data']['bags_out'],
                'total_bags': camera_info['data']['total_bags'],
                'counting_active': camera_info['data'].get('counting_active', False)
            })
        
        return jsonify({
            'timestamp': datetime.now().isoformat(),
            'cameras': live_data
        })
        
    except Exception as e:
        logger.error(f"Error in live status: {e}")
        return jsonify({'error': 'Failed to collect camera data'}), 500

@app.route('/cam6/api/system_overview')
def get_system_overview():
    """Get system overview with aggregated statistics"""
    try:
        # Construct base URL dynamically from the request
        scheme = request.scheme  # http or https
        host = request.host      # domain:port or IP:port
        base_url = f"{scheme}://{host}"
        
        all_camera_data = collect_all_camera_data(base_url)
        
        total_in = 0
        total_out = 0
        online_count = 0
        active_counting = 0
        
        camera_statuses = []
        
        for camera_id, camera_info in all_camera_data.items():
            data = camera_info['data']
            
            if data['status'] == 'online':
                online_count += 1
                total_in += data['bags_in']
                total_out += data['bags_out']
                
            if data.get('counting_active', False):
                active_counting += 1
                
            camera_statuses.append({
                'camera_id': camera_id,
                'name': camera_info['name'],
                'status': data['status'],
                'counting_active': data.get('counting_active', False)
            })
        
        return jsonify({
            'timestamp': datetime.now().isoformat(),
            'system_totals': {
                'total_bags_in': total_in,
                'total_bags_out': total_out,
                'net_bags': total_in - total_out,
                'total_bags': total_in + total_out
            },
            'system_health': {
                'total_cameras': len(CAMERA_CONFIGS),
                'online_cameras': online_count,
                'offline_cameras': len(CAMERA_CONFIGS) - online_count,
                'cameras_counting': active_counting,
                'system_uptime_percent': round((online_count / len(CAMERA_CONFIGS)) * 100, 1)
            },
            'camera_statuses': camera_statuses
        })
        
    except Exception as e:
        logger.error(f"Error in system overview: {e}")
        return jsonify({'error': 'Failed to collect system data'}), 500


# --- Threaded Video Capture ---
class VideoCaptureThread:
    def __init__(self, src, width=None, height=None):
        self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        # Set buffer size to 1 to reduce latency and prevent buildup
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Set FPS to reasonable value to prevent overload
        self.cap.set(cv2.CAP_PROP_FPS, 15)
        if width and height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.q = queue.Queue(maxsize=2)  # Slightly larger buffer for stability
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
                # Skip frame if queue is full to prevent blocking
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
        # Clear remaining frames from queue
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break


# --- Optimized Detection Loop ---
# Get frame skip from environment variable (default: 3)
FRAME_SKIP = int(os.getenv("FRAME_SKIP", 3))
logger.info(f"Using frame skip: {FRAME_SKIP} (processing 1 out of every {FRAME_SKIP} frames)")
INFER_IMG_SIZE = 320  # Lower inference size for speed and reduced memory usage

# Memory management settings
MAX_BATCH_SIZE = 1  # Process one frame at a time
TORCH_DEVICE_MEM_FRACTION = 0.7  # Limit GPU memory usage

# FPS calculation variables
fps_start_time = 0
fps_frame_count = 0
fps_update_interval = 1.0  # Update FPS every 1 second


def detection_loop():
    global camera_confidence, latest_frame, stream_up  # bag_in, bag_out, counting_active

    # Use threaded video capture
    cap = VideoCaptureThread(RTSP_URL, width=INFER_IMG_SIZE, height=INFER_IMG_SIZE)
    stream_up = True
    frame_count = 0
    last_results_cement = None
    last_results_fleet = None
    last_frame_clean = None  # Initialize last_frame_clean

    # Initialize tracking variables using the Tracker class
    tracker = Tracker()
    previous_positions = {}  # Track previous positions for direction detection

    # Dictionary to track which lines objects have crossed and in which direction
    # Format: {object_id_line_idx: (timestamp, direction)}
    # crossed_lines = {}

    # FPS calculation variables
    fps = 0.0
    fps_start_time = time.time()
    fps_frame_count = 0

    # Memory management
    import gc
    memory_check_counter = 0
    cleanup_counter = 0

    while True:
        start_time = time.time()
        # Get frame from camera with improved error handling
        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning(f"[{CAMERA_ID}] Failed to get frame from camera")
            stream_up = False
            time.sleep(0.5)
            continue
        frame_count += 1
        if frame is None:
            continue
        # Only run detection every N frames
        if frame_count % FRAME_SKIP == 0:
            try:
                # Memory management - periodically clean up
                memory_check_counter += 1
                if memory_check_counter >= 10:  # Check every 10 detection cycles
                    if device == 'cuda':
                        torch.cuda.empty_cache()
                    gc.collect()
                    memory_check_counter = 0

                # Run YOLO with memory-efficient settings and confidence threshold
                last_results_cement = model_cement(frame, conf=CONF_THRESHOLD, imgsz=INFER_IMG_SIZE,
                                                   batch=MAX_BATCH_SIZE, verbose=False)

                # Only run second model if first one succeeded
                last_results_fleet = model_fleet(frame, conf=CONF_THRESHOLD, imgsz=INFER_IMG_SIZE, batch=MAX_BATCH_SIZE,
                                                 verbose=False)

                # Store a clean copy of the frame (before overlays)
                last_frame_clean = frame.copy()
            except RuntimeError as e:
                if 'out of memory' in str(e):
                    # Handle OOM error gracefully
                    logger.error(f"CUDA out of memory error: {e}")
                    if device == 'cuda':
                        torch.cuda.empty_cache()
                    gc.collect()
                    # Skip this frame
                    continue
                else:
                    # Re-raise if it's not an OOM error
                    raise
        else:
            # Use last detection results, just update the frame
            frame = last_frame_clean.copy() if last_frame_clean is not None else frame
        results_cement = last_results_cement
        results_fleet = last_results_fleet
        max_frame_confidence = 0.0

        # ---------- Cement bag logic ----------
        # We're now using the fixed line from environment variables

        if results_cement is not None:
            try:
                # Process detections and prepare for tracking exactly like in working code
                detections = []
                detection_info = {}  # Store class and confidence for each detection

                # Extract boxes using the same method as in working_code
                for r in results_cement[0].boxes.data.tolist():
                    x1, y1, x2, y2, score, class_id = r
                    max_frame_confidence = max(max_frame_confidence, score)

                    if score > CONF_THRESHOLD:
                        # Convert to x, y, w, h format for tracker
                        detection_box = [int(x1), int(y1), int(x2) - int(x1), int(y2) - int(y1)]
                        detections.append(detection_box)

                        # Store detection info for later use
                        detection_key = f"{int(x1)}_{int(y1)}_{int(x2) - int(x1)}_{int(y2) - int(y1)}"

                        # Get actual class name from YOLO model (improved reliability)
                        try:
                            class_name = model_cement.names[int(class_id)]
                        except (KeyError, IndexError):
                            class_name = f"Class_{int(class_id)}"  # Fallback if class name not found

                        detection_info[detection_key] = {'class': class_name, 'confidence': score}

                        # Draw detection box (before tracking) for debugging
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 1)

                # Update tracker with new detections
                tracked_objects = tracker.update(detections)

                # Process tracked objects
                for obj in tracked_objects:
                    x, y, w, h, object_id = obj

                    # Find matching detection info for this tracked object
                    detection_key = f"{x}_{y}_{w}_{h}"
                    class_name = "Unknown"
                    confidence = 0.0
                    if detection_key in detection_info:
                        class_name = detection_info[detection_key]['class']
                        confidence = detection_info[detection_key]['confidence']
                    else:
                        # Try to find the closest matching detection (improved reliability)
                        for key, info in detection_info.items():
                            key_parts = key.split('_')
                            if len(key_parts) == 4:
                                kx, ky, kw, kh = map(int, key_parts)
                                # Check if this detection is close to the tracked object
                                if abs(x - kx) < 20 and abs(y - ky) < 20:
                                    class_name = info['class']
                                    confidence = info['confidence']
                                    break

                    # Calculate center of the box
                    cx = x + w // 2
                    cy = y + h // 2
                    center = (cx, cy)

                    # Check for line crossings if we have previous position
                    if object_id in previous_positions:
                        prev_position = previous_positions[object_id]
                        current_time = time.time()

                        # Check each line for crossings
                        for i, (line_start, line_end) in enumerate(lines):
                            line_color = line_colors[i]
                            line_direction = count_directions[i]

                            # Check if the object crossed this line
                            prev_side = is_crossing_line(prev_position, (line_start, line_end))
                            current_side = is_crossing_line(center, (line_start, line_end))

                            # Only process if the object has crossed the line
                            if prev_side != current_side:
                                # Determine the movement direction
                                movement_direction = calculate_direction(
                                    prev_position, center, line_start, line_end
                                )

                                # Create color group key for deduplication (ignore direction)
                                # color_group_key = get_color_group_key(line_color)
                                # object_group_key = f"{object_id}_{color_group_key}"

                                # Check if this object has been counted in this color-direction group recently
                                # current_time = time.time()
                                # if object_group_key in crossed_groups:
                                #     last_cross_time, last_direction = crossed_groups[object_group_key]
                                #     time_since_last = current_time - last_cross_time
                                #     # Only count if it's been more than 1.5 seconds since last crossing
                                #     # or the direction has changed
                                #     if (time_since_last < 1.5) and (movement_direction == last_direction):
                                #         continue

                                # Check if the movement direction matches the line's counting direction
                                # count_this = False
                                # if ((line_direction == "left" and movement_direction == "OUT") or
                                #         (line_direction == "right" and movement_direction == "IN") or
                                #         (line_direction == "up" and movement_direction == "OUT") or
                                #         (line_direction == "down" and movement_direction == "IN")):
                                #     count_this = True

                                # if count_this and counting_active:
                                #     # Increment appropriate directional counter
                                #     if movement_direction == "IN":
                                #         bag_in += 1
                                #         direction_text = "IN"
                                #     else:
                                #         bag_out += 1
                                #         direction_text = "OUT"

                                #     crossed_groups[object_group_key] = (current_time, movement_direction)
                                #     total_count = bag_in + bag_out
                                #     logger.info(
                                #         f"[{CAMERA_ID}] ✅ Bag {direction_text} at line {i + 1} (Color Group: {color_group_key})! In: {bag_in}, Out: {bag_out}, Total: {total_count}")

                    # Draw bounding box with class name and confidence
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                    cv2.putText(frame, f'{class_name}: {confidence:.2f}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                (0, 255, 0), 2)

                    # Indicate if this bag has been counted
                    # crossing_key = f"{object_id}_0"  # Only one line in this case
                    # if crossing_key in crossed_lines:
                    #     cv2.putText(frame, "Counted", (cx, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

                    # Update previous position for next frame
                    previous_positions[object_id] = center
            except Exception as e:
                logger.error(f"Error in detection processing: {e}")
                import traceback
                logger.error(traceback.format_exc())
        # Update camera confidence
        camera_confidence = max_frame_confidence

        # Draw all counting lines with their respective colors and directions
        # for i, (line_start, line_end) in enumerate(lines):
        #     line_color = line_colors[i] if i < len(line_colors) else (0, 0, 255)
        #     line_direction = count_directions[i] if i < len(count_directions) else "left"

        #     # Draw the line
        #     # cv2.line(frame, line_start, line_end, line_color, 2)

        #     # Add line number label
        #     mid_x = (line_start[0] + line_end[0]) // 2
        #     mid_y = (line_start[1] + line_end[1]) // 2
        #     cv2.putText(frame, f"{i + 1}", (mid_x, mid_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, line_color, 2)

        #     # Draw an arrow to indicate counting direction
        #     arrow_length = 30
        #     arrow_start = (mid_x, mid_y)
        #     arrow_end = None

        #     if line_direction == "left":
        #         arrow_end = (arrow_start[0] - arrow_length, arrow_start[1])
        #     elif line_direction == "right":
        #         arrow_end = (arrow_start[0] + arrow_length, arrow_start[1])
        #     elif line_direction == "up":
        #         arrow_end = (arrow_start[0], arrow_start[1] - arrow_length)
        #     elif line_direction == "down":
        #         arrow_end = (arrow_start[0], arrow_start[1] + arrow_length)

        #     # if arrow_end:
        #     #     cv2.arrowedLine(frame, arrow_start, arrow_end, (0, 255, 255), 2)
        # ---------- Final frame ----------
        end_time = time.time()
        frame_time = end_time - start_time

        # Update FPS calculation
        fps_frame_count += 1
        elapsed_time = time.time() - fps_start_time

        # Update FPS every second for more stable reading
        if elapsed_time > fps_update_interval:
            # Calculate actual FPS based on frames processed in the interval
            current_fps = fps_frame_count / elapsed_time
            # Apply exponential moving average for smoother FPS display
            if fps == 0.0:  # First calculation
                fps = current_fps
            else:
                fps = FPS_SMOOTHING * fps + (1.0 - FPS_SMOOTHING) * current_fps

            # Reset counters
            fps_start_time = time.time()
            fps_frame_count = 0

        font_scale = 0.6
        thickness = 2

        # Draw Bag Count in red at the top left
        # Group 1: Bag counting information
        # cv2.putText(frame, f"Bag In: {bag_in}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
        # cv2.putText(frame, f"Bag Out: {bag_out}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255),
        #             thickness)

        # Group 2: System information (large gap from counting group)
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 255), thickness)

        # Draw Camera ID in green below FPS
        cv2.putText(frame, f"Camera: {CAMERA_ID}", (10, 165), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0),
                    thickness)

        ret, jpeg = cv2.imencode('.jpg', frame)
        if ret:
            latest_frame = jpeg.tobytes()

        # Periodic memory cleanup to prevent gradual slowdown
        cleanup_counter += 1
        if cleanup_counter % 300 == 0:  # Every 300 frames (~20 seconds at 15 FPS)
            # Clean up old entries from crossed_groups (older than 10 seconds)
            # current_time = time.time()
            # keys_to_remove = []
            # for key, (timestamp, direction) in crossed_groups.items():
            #     if current_time - timestamp > 10.0:
            #         keys_to_remove.append(key)
            # for key in keys_to_remove:
            #     del crossed_groups[key]

            # Force garbage collection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # logger.info(f"[{CAMERA_ID}] Memory cleanup: removed {len(keys_to_remove)} old tracking entries")

        # Update performance statistics
        performance_stats['last_frame_time'] = frame_time
        performance_stats['last_detection_speed'] = fps
        performance_stats['avg_fps'] = fps

        # Adaptive sleep to maintain consistent frame rate without overloading CPU
        # Only sleep if processing was very fast
        if frame_time < 0.01:  # If processing took less than 10ms
            time.sleep(0.005)  # Sleep for 5ms

    cap.release()
    cv2.destroyAllWindows()


t = threading.Thread(target=detection_loop)
t.daemon = True
t.start()

if __name__ == "__main__":
    # Get port from environment variable or use default
    port = int(os.getenv("PORT", 5002))
    print(f"Starting server on port {port}")
    app.run(host="0.0.0.0", port=port)
