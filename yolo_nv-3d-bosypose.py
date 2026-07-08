import cv2
import numpy as np
import os
from ultralytics import YOLO
import onnxruntime as ort

np.random.seed(42)
TRACK_COLORS = {i: tuple(np.random.randint(0, 255, 3).tolist()) for i in range(5000)}
track_history = {}
MAX_TRAIL = 20

# Standard BodyPose3DNet/NVIDIA topology (example indices)
# You may need to verify your specific model's index map
# Color definitions (BGR)
COLOR_LEFT = (255, 0, 0)    # Blue
COLOR_RIGHT = (0, 0, 255)   # Red
COLOR_CENTER = (0, 255, 0)  # Green

# Topology: Define which joints connect to each other
# Example based on typical BodyPose3DNet connections
# List of (joint_start, joint_end) tuples
SKELETON_CONNECTIONS = [
    # (15, 16), (16, 17), (17, 18), (18, 19), (6, 15), # Nose, eyes, ears, neck
    (16, 17),  (16, 18),  (17, 19), # Nose, eyes, ears, neck
    (0, 3), (3, 6), (6, 15), # Center
    (6, 20), (20, 22), (22, 24), (24, 26), (24, 28), (24, 30), (24, 32), # Left Arm
    (6, 21), (21, 23), (23, 25), (25, 27), (25, 29), (25, 31), (25, 33), # Right Arm
    (1, 4), (4, 7), (7, 11), (11, 13), (13, 7), # Left Leg
    (2, 5), (5, 8), (8, 10), (10, 14), (14, 8), # Right Leg
    (1, 2) # Hip connection
]

# Helper to determine color based on joint index
def get_color(idx1, idx2):
    left_indices = [1, 4, 7, 10, 13, 20, 22, 24, 26, 28, 30]
    right_indices = [2, 5, 8, 11, 14, 21, 23, 25, 27, 29, 31]
    
    if idx1 in left_indices or idx2 in left_indices:
        return COLOR_LEFT
    elif idx1 in right_indices or idx2 in right_indices:
        return COLOR_RIGHT
    return COLOR_CENTER

def process_frame(image, model):
    results = model.track(image, imgsz=640*2, verbose=False, persist=True, tracker="bytetrack.yaml")
    detections = []
    
    if not results or results[0].boxes is None or results[0].boxes.id is None:
        return detections

    for box, conf, cls, oid in zip(results[0].boxes.xyxy, 
                                   results[0].boxes.conf, 
                                   results[0].boxes.cls, 
                                   results[0].boxes.id):
        x1, y1, x2, y2 = map(int, box)
        detections.append({
            "id": int(oid),
            "bbox": (x1, y1, x2, y2),
            "class": results[0].names[int(cls)],
            "score": float(conf)
        })
    return detections

def get_pose(person_crop):
    """Run BodyPose3DNet on a single person crop."""
    img = cv2.resize(person_crop, (192, 256))
    img = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]
    
    feed = {
        'input0': img,
        'k_inv': np.zeros((1, 3, 3), dtype=np.float32),
        't_form_inv': np.zeros((1, 3, 3), dtype=np.float32),
        'scale_normalized_mean_limb_lengths': np.ones((1, 36), dtype=np.float32),
        'mean_limb_lengths': np.zeros((1, 36), dtype=np.float32)
    }
    return pose_session.run(None, feed)[0][0] # Returns keypoints

def draw_pose(img, pts, bbox):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    
    # Convert points to pixel space
    coords = []
    for p in pts:
        px = int(x1 + (p[0] * w / 192))
        py = int(y1 + (p[1] * h / 256))
        coords.append((px, py))
        
    # Draw Lines
    for (i, j) in SKELETON_CONNECTIONS:
        color = get_color(i, j)
        cv2.line(img, coords[i], coords[j], color, 2)
        
    # Draw Joints
    for (px, py) in coords:
        cv2.circle(img, (px, py), 2, (255, 255, 255), -1) # White joint dots
        cv2.circle(img, (px, py), 4, (255, 255, 255), 1) # White joint dots

        
    return img

def draw_annotations(image, detections, padding=5):
    global track_history
    img = image.copy()

    for det in detections:
        tid, (x1, y1, x2, y2), label, score = det["id"], det["bbox"], det["class"], det["score"]
        
        # Apply padding for visual box
        x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
        x2, y2 = min(img.shape[1], x2 + padding), min(img.shape[0], y2 + padding)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        
        txt = f"{label} {tid} ({score:.2f})"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 4), (x1 + tw + 4, y1), (0, 0, 0), -1)
        cv2.putText(img, txt, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        color = TRACK_COLORS.get(tid, (0, 255, 0))
        cv2.circle(img, (cx, cy), 4, color, -1)

        if tid not in track_history:
            track_history[tid] = []
        track_history[tid].append((cx, cy))
        if len(track_history[tid]) > MAX_TRAIL:
            track_history[tid].pop(0)

        pts = track_history[tid]
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], color, 2)

    return img

if __name__ == "__main__":
    # video_path = "/home/bharath/Downloads/test_codes/hcl_tasks/hcl_task10/PoCs/15_Smart_GYM/inputs/trimmedVideo_1.mp4"
    video_path ='inputs/trimmedVideo_720p.mp4'
    resize_w, resize_h = 1280, 720
    
    model = YOLO("/home/bharath/Downloads/test_codes/models/yolov8n.pt")
    model.overrides.update({"conf": 0.3, "iou": 0.4, "classes": [0]})
    model.to("cuda")
    # Global Pose Session
    POSE_MODEL = "/home/bharath/Downloads/test_codes/NVIDIA/deepstream_reference_apps/deepstream-tracker-3d-multi-view/models/BodyPose3DNet/bodypose3dnet_accuracy.onnx"
    pose_session = ort.InferenceSession(POSE_MODEL, providers=["CUDAExecutionProvider"])


    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    output_path = f"outputs/yolo_nv-3d-bosypose_{os.path.basename(video_path)}"
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 25, (resize_w, resize_h))

    frame_id = 0
    SKIP_FRAMES = 3
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (resize_w, resize_h))
        dets = process_frame(frame, model)
        
        # 1. First, draw tracks/boxes
        frame_out = draw_annotations(frame, dets, padding =1)
        
        # 2. Add Pose per Person
        for det in dets:
            x1, y1, x2, y2 = det["bbox"]
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size > 0:
                pts = get_pose(person_crop)
                frame_out = draw_pose(frame_out, pts, det["bbox"])

        # out.write(frame_out)
        
        # Use frame_out here, not out_frame
        cv2.imshow('output', frame_out)
        
        # Skip frames logic
        if frame_id % (SKIP_FRAMES + 1) != 0:
            writer.write(frame_out) # Write the raw frame to maintain video continuity
            frame_id += 1
            continue
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()



    cap.release()
    out.release()