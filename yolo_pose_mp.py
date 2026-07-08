import cv2
import time
import numpy as np
from ultralytics import YOLO
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks import python

# ---------------- Models ----------------
YOLO_MODEL_PATH = '/home/bharath/Downloads/test_codes/models/yolov8m_P-H.pt'
POSE_MODEL_PATH = '/home/bharath/Downloads/test_codes/models/pose_landmarker_lite.task'

# Initialize models
try:
    yolo_model = YOLO(YOLO_MODEL_PATH)
except Exception as exc:
    raise RuntimeError(f'Unable to load YOLO model from {YOLO_MODEL_PATH}: {exc}') from exc

base_options = python.BaseOptions(model_asset_path=POSE_MODEL_PATH)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    output_segmentation_masks=True,
)
pose = vision.PoseLandmarker.create_from_options(options)


def map_landmarks_to_frame(landmarks, bbox, frame_h, frame_w):
    """Map normalized MediaPipe landmarks into full-frame pixel coordinates."""
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = max(x1 + 1, int(x2))
    y2 = max(y1 + 1, int(y2))

    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    mapped = []

    for landmark in landmarks:
        visibility = getattr(landmark, 'visibility', 1.0)
        if visibility is not None and visibility < 0.2:
            mapped.append(None)
            continue
        px = int(x1 + landmark.x * crop_w)
        py = int(y1 + landmark.y * crop_h)
        px = np.clip(px, 0, frame_w - 1)
        py = np.clip(py, 0, frame_h - 1)
        mapped.append((px, py))

    return mapped


def draw_pose_landmarks(frame, bbox, landmarks, color=(0, 255, 255)):
    """Draw MediaPipe pose joints and connections on the frame."""
    frame_h, frame_w = frame.shape[:2]
    mapped = map_landmarks_to_frame(landmarks, bbox, frame_h, frame_w)

    for point in mapped:
        if point is None:
            continue
        cv2.circle(frame, point, 2, color, -1)

    # for start, end in mp.solutions.pose.POSE_CONNECTIONS:
    #     if start >= len(mapped) or end >= len(mapped):
    #         continue
    #     p1, p2 = mapped[start], mapped[end]
    #     if p1 is None or p2 is None:
    #         continue
    #     cv2.line(frame, p1, p2, (255, 255, 255), 1)


def estimate_body_angles(landmarks, bbox):
    """Estimate pose orientation from shoulder/hip landmarks."""
    frame_h, frame_w = 0, 0
    mapped = map_landmarks_to_frame(landmarks, bbox, frame_h, frame_w)
    if len(landmarks) < 25:
        return None

    def get_point(idx):
        point = mapped[idx]
        if point is None:
            return None
        return np.array(point, dtype=np.float32)

    l_sh = get_point(11)
    r_sh = get_point(12)
    l_hp = get_point(23)
    r_hp = get_point(24)

    if l_sh is None or r_sh is None or l_hp is None or r_hp is None:
        return None

    shoulder_mid = (l_sh + r_sh) / 2.0
    hip_mid = (l_hp + r_hp) / 2.0
    torso_vec = hip_mid - shoulder_mid
    shoulder_vec = r_sh - l_sh

    roll = np.degrees(np.arctan2(shoulder_vec[1], shoulder_vec[0]))
    pitch = np.degrees(np.arctan2(torso_vec[1], torso_vec[0])) - 90.0
    yaw = np.degrees(np.arctan2(shoulder_vec[0], shoulder_vec[1]))

    return roll, pitch, yaw, shoulder_mid



def draw_3d_person_box(frame, bbox, landmarks, person_id, confidence):

    frame_h, frame_w = frame.shape[:2]
    mapped = map_landmarks_to_frame(landmarks, bbox, frame_h, frame_w)

    def get_point(idx):
        if idx >= len(mapped):
            return None
        p = mapped[idx]
        if p is None:
            return None
        return np.array(p, dtype=np.float32)

    # -----------------------------
    # BODY LANDMARKS
    # -----------------------------
    l_sh = get_point(11)
    r_sh = get_point(12)

    l_hp = get_point(23)
    r_hp = get_point(24)

    l_ank = get_point(27)
    r_ank = get_point(28)

    nose = get_point(0)

    if any(v is None for v in [l_sh, r_sh, l_hp, r_hp, l_ank, r_ank, nose]):
        return

    shoulder_mid = (l_sh + r_sh) / 2
    hip_mid = (l_hp + r_hp) / 2
    ankle_mid = (l_ank + r_ank) / 2

    # ----------------------------------------------------
    # Estimate head position
    # ----------------------------------------------------
    torso = hip_mid - shoulder_mid
    torso_len = np.linalg.norm(torso)

    if torso_len < 5:
        return

    up = -torso / torso_len

    head = shoulder_mid + up * torso_len * 0.45

    body_height = np.linalg.norm(head - ankle_mid)

    # ----------------------------------------------------
    # Box size
    # ----------------------------------------------------
    shoulder_width = np.linalg.norm(r_sh - l_sh)

    box_w = shoulder_width * 0.9
    box_h = body_height * 0.9
    box_d = shoulder_width * 0.5

    # ----------------------------------------------------
    # BODY ORIENTATION
    # ----------------------------------------------------

    # Body right direction
    x_axis = r_sh - l_sh
    x_axis /= np.linalg.norm(x_axis)

    # Body up direction
    y_axis = shoulder_mid - hip_mid
    y_axis /= np.linalg.norm(y_axis)

    # Estimate yaw from nose relative to shoulders
    nose_offset = nose[0] - shoulder_mid[0]
    yaw = np.clip(nose_offset / max(shoulder_width, 1.0), -1.0, 1.0)
    yaw *= np.deg2rad(65)

    # Shoulder roll
    roll = np.arctan2(x_axis[1], x_axis[0])

    # Rotation around image plane
    c = np.cos(roll)
    s = np.sin(roll)

    R_roll = np.array([
        [ c,-s,0],
        [ s, c,0],
        [ 0, 0,1]
    ],dtype=np.float32)

    cy=np.cos(yaw)
    sy=np.sin(yaw)

    R_yaw=np.array([
        [ cy,0, sy],
        [ 0 ,1, 0 ],
        [-sy,0, cy]
    ],dtype=np.float32)

    R = R_roll @ R_yaw

    # ----------------------------------------------------
    # 3D BOX
    # ----------------------------------------------------

    hw = box_w 
    hh = box_h
    hd = box_d

    corners = np.array([
        [-hw,-hh,-hd],
        [ hw,-hh,-hd],
        [ hw, hh,-hd],
        [-hw, hh,-hd],

        [-hw,-hh, hd],
        [ hw,-hh, hd],
        [ hw, hh, hd],
        [-hw, hh, hd],
    ], dtype=np.float32)

    center = (head + ankle_mid) / 2

    rotated = corners @ R.T

    f = 500
    z_offset = 800

    pts = []

    for p in rotated:

        Z = p[2] + z_offset

        X = center[0] + f * p[0] / Z
        Y = center[1] + f * p[1] / Z

        pts.append((int(X), int(Y)))

    edges = [

        (0,1),(1,2),(2,3),(3,0),

        (4,5),(5,6),(6,7),(7,4),

        (0,4),(1,5),(2,6),(3,7)

    ]

    for a,b in edges:
        cv2.line(frame, pts[a], pts[b], (0,255,0), 2)

    # ----------------------------------------------------
    # DRAW BODY AXIS
    # ----------------------------------------------------

    axis_len = shoulder_width * 0.7

    ox = int(center[0])
    oy = int(center[1])

    X = R[:,0]*axis_len
    Y = R[:,1]*axis_len
    Z = R[:,2]*axis_len

    cv2.line(
        frame,
        (ox,oy),
        (int(ox+X[0]), int(oy+X[1])),
        (0,0,255),
        3
    )

    cv2.line(
        frame,
        (ox,oy),
        (int(ox+Y[0]), int(oy+Y[1])),
        (0,255,0),
        3
    )

    cv2.line(
        frame,
        (ox,oy),
        (int(ox+Z[0]), int(oy+Z[1])),
        (255,0,0),
        3
    )

    x1,y1,x2,y2 = map(int,bbox)

    cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)

    cv2.putText(
        frame,
        f"Person {person_id} {confidence*100:.1f}%",
        (x1,max(15,y1-10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255,255,255),
        1
    )



def draw_3d_person_box_(frame, bbox, landmarks, person_id, confidence):
    """Draw a simple 3D-style box around a person using pose landmarks."""
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
    x2 = max(x1 + 1, x2)
    y2 = max(y1 + 1, y2)

    frame_h, frame_w = frame.shape[:2]
    mapped = map_landmarks_to_frame(landmarks, bbox, frame_h, frame_w)
    if len(landmarks) < 25:
        return

    def get_point(idx):
        point = mapped[idx]
        if point is None:
            return None
        return np.array(point, dtype=np.float32)

    l_sh = get_point(11)
    r_sh = get_point(12)
    l_hp = get_point(27) #23 31 27
    r_hp = get_point(28) #24 32 28
    nose = get_point(0)

    # Correct way to check for None in individual variables
    if l_sh is None or r_sh is None or l_hp is None or r_hp is None or nose is None:
        return

    # shoulder_mid = (l_sh + r_sh) / 2.0
    # hip_mid = (l_hp + r_hp) / 2.0
    # center = (shoulder_mid + hip_mid) / 2.0

    # # Use the box size as a base for the 3D box dimensions.
    # box_w = max(40, (x2 - x1) // 2)
    # box_h = max(60, (y2 - y1) // 2)
    # box_d = max(40, min(box_w, box_h) // 2)


    # Estimate Head and Toe based on existing landmark ratios
    shoulder_mid = (l_sh + r_sh) / 2.0
    hip_mid = (l_hp + r_hp) / 2.0
    torso_vec = hip_mid - shoulder_mid
    torso_len = np.linalg.norm(torso_vec)
    
    # Vector pointing up towards head and down towards feet
    up_vec = -torso_vec / torso_len
    down_vec = torso_vec / torso_len
    
    # Estimate: Head is 0.2 torso lengths above shoulders, Toe is 1.6 below hips
    head_pos = shoulder_mid + (up_vec * torso_len * 0.25)
    toe_pos = hip_mid + (down_vec * torso_len * 1.6)
    
    # Update 'center' to be the midpoint between estimated head and toe
    center = (head_pos + toe_pos) / 2.0



    # Calculate dimensions based on actual pose spread
    shoulder_width = np.linalg.norm(r_sh - l_sh)
    # Approximate body height from shoulder to ankle
    # Use hip or ankle landmarks for a tighter fit
    # torso_height = np.linalg.norm((l_hp + r_hp) / 2 - (l_sh + r_sh) / 2)
    torso_height = np.linalg.norm(hip_mid - shoulder_mid)

    # Set box dimensions relative to body size, not YOLO box size
    box_w = max(40, int(shoulder_width)) # 80% of shoulder width
    # box_h = max(60, int(torso_height * 1.5))   # Tighter vertical fit
    box_h = max(60, (y2 - y1) // 2)
    
    box_d = max(30, int(shoulder_width * 0.4)) # Proportionate depth


    # shoulder_vec = r_sh - l_sh
    # torso_vec = hip_mid - shoulder_mid

    shoulder_vec = up_vec
    torso_vec = toe_pos


    roll = np.arctan2(shoulder_vec[1], shoulder_vec[0])
    pitch = np.arctan2(torso_vec[1], torso_vec[0]) - (np.pi / 2.0) 
    yaw = np.arctan2(nose[0] - shoulder_mid[0], max(1.0, np.linalg.norm(shoulder_vec)))

    roll = roll 
    pitch = pitch
    yaw = yaw

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)], [0.0, np.sin(pitch), np.cos(pitch)]])
    Ry = np.array([[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0], [-np.sin(yaw), 0.0, np.cos(yaw)]])
    Rz = np.array([[np.cos(roll), -np.sin(roll), 0.0], [np.sin(roll), np.cos(roll), 0.0], [0.0, 0.0, 1.0]])
    R = Rz @ Ry @ Rx

    half_w = box_w 
    half_h = box_h
    half_d = box_d 

    corners = np.array([
        [-half_w, -half_h, -half_d],
        [ half_w, -half_h, -half_d],
        [ half_w,  half_h, -half_d],
        [-half_w,  half_h, -half_d],
        [-half_w, -half_h,  half_d],
        [ half_w, -half_h,  half_d],
        [ half_w,  half_h,  half_d],
        [-half_w,  half_h,  half_d],
    ], dtype=np.float32)

    rotated = corners @ R.T
    proj = rotated.copy()
    depth_factor = max(0.1, box_d / 200.0)
    proj[:, 0] += rotated[:, 2] * depth_factor
    proj[:, 1] -= rotated[:, 2] * (depth_factor)
    proj[:, :2] += center

    corners_2d = proj[:, :2].astype(int)
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]

    for a, b in edges:
        cv2.line(frame, tuple(corners_2d[a]), tuple(corners_2d[b]), (0, 255, 0), 2)

    axis_scale = max(20, box_w // 3)
    x_axis = (R @ np.array([axis_scale, 0.0, 0.0]))[:2]
    y_axis = (R @ np.array([0.0, axis_scale, 0.0]))[:2]
    z_axis = (R @ np.array([0.0, 0.0, axis_scale]))[:2]

    cv2.line(frame, tuple(center.astype(int)), tuple((center + x_axis).astype(int)), (0, 0, 255), 3)
    cv2.line(frame, tuple(center.astype(int)), tuple((center + y_axis).astype(int)), (0, 255, 0), 3)
    cv2.line(frame, tuple(center.astype(int)), tuple((center + z_axis).astype(int)), (255, 0, 0), 3)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.circle(frame, tuple(center.astype(int)), 4, (0, 0, 255), -1)

    label = f'Person {int(person_id)} {confidence * 100:.1f}%'
    cv2.putText(frame, label, (x1, max(15, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)



    ## front 3Dbbox face
    # The local 3D position of the "X" mark on the front face
    x_mark_3d = np.array([0.0, 0.0, half_d], dtype=np.float32)
    # Rotate the mark
    x_mark_rotated = (x_mark_3d @ R.T)

    # Apply the same projection logic used for the corners
    x_mark_proj = x_mark_rotated.copy()
    x_mark_proj[0] += x_mark_proj[2] * depth_factor
    x_mark_proj[1] -= x_mark_proj[2] * (depth_factor * 0.35)
    x_mark_proj[:2] += center

    # Convert to integer for drawing
    x_center = x_mark_proj[:2].astype(int)

    # Define local vectors for the X arms (length 10)
    arm_len = 10
    # Local vectors for the two arms of the X
    arm1_local = np.array([arm_len, arm_len, 0.0])
    arm2_local = np.array([-arm_len, arm_len, 0.0])

    # Rotate arms by R (using the same R as the box)
    arm1_rotated = (arm1_local @ R.T)[:2]
    arm2_rotated = (arm2_local @ R.T)[:2]

    # Draw the lines centered at x_center
    cv2.line(frame, tuple(x_center - arm1_rotated.astype(int)), tuple(x_center + arm1_rotated.astype(int)), (0, 0, 255), 2)
    cv2.line(frame, tuple(x_center - arm2_rotated.astype(int)), tuple(x_center + arm2_rotated.astype(int)), (0, 0, 255), 2)




def process(image, frame_id, track=False, max_persons=100):
    if not track:
        return image

    results = yolo_model.track(
        image,
        imgsz=640,
        verbose=False,
        device=0,
        persist=True,
        tracker='bytetrack.yaml',
    )

    for predictions in results:
        if predictions is None or predictions.boxes is None or predictions.boxes.id is None:
            continue

        boxes = predictions.boxes
        ids = boxes.id
        confs = boxes.conf
        total_persons = len(boxes)
        persons_to_process = total_persons if max_persons is None else min(max_persons, total_persons)

        for idx in range(persons_to_process):
            bbox = boxes.xyxy[idx].detach().cpu().numpy()
            person_id = int(ids[idx])
            confidence = float(confs[idx])

            x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
            x2 = max(x1 + 1, x2)
            y2 = max(y1 + 1, y2)

            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = pose.detect(mp_image)

            if not pose_result.pose_landmarks:
                continue

            landmarks = pose_result.pose_landmarks[0]
            draw_pose_landmarks(image, bbox, landmarks)
            draw_3d_person_box(image, bbox, landmarks, person_id, confidence)

    return image


if __name__ == '__main__':
    # cap = cv2.VideoCapture(0)
    cap = cv2.VideoCapture('inputs/trimmedVideo_720p.mp4')
    frame_width, frame_height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('outputs/output_yolo-mp-pose.mp4', fourcc, 30, (frame_width, frame_height))

    if not cap.isOpened():
        print('Error: Could not open video file.')
        exit()

    frame_id, start_time, fps = 0, time.time(), ''
    while True:
        frame_id += 1
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (frame_width, frame_height))
        frame = process(frame, frame_id, track=True)

        if frame_id % 10 == 0:
            elapsed_time = time.time() - start_time
            fps = f'FPS: {10 / elapsed_time:.2f}'
            start_time = time.time()

        cv2.imshow('YOLO + MediaPipe pose', frame)
        out.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
