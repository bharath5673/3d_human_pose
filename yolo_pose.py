import cv2
import numpy as np
import time
import json
from collections import deque
from ultralytics import YOLO

# Load YOLO model
model = YOLO('/home/bharath/Downloads/test_codes/models/yolov8m-pose.pt')  # Load a pre-trained model

# Model configuration
model.overrides['conf'] = 0.3  # NMS confidence threshold
model.overrides['iou'] = 0.4  # NMS IoU threshold
model.overrides['agnostic_nms'] = False  # NMS class-agnostic
model.overrides['max_det'] = 1000  # Maximum detections per image
# model.overrides['classes'] = 0  # Define specific class for detection

# Random colors for visualization
colors = np.random.randint(0, 255, size=(80, 3), dtype='uint8')


# Define keypoint connections
LEFT_BODY_CONNECTIONS = [
    (0, 1), (1, 3),     # Nose to Left Eye to Left Ear
    (5, 7), (7, 9),     # Left Shoulder -> Left Elbow -> Left Wrist
    (5, 11), (11, 13), (13, 15) # Left Shoulder -> Left Hip -> Left Knee -> Left Ankle
]

RIGHT_BODY_CONNECTIONS = [
    (0, 2), (2, 4),     # Nose to Right Eye to Right Ear
    (6, 8), (8, 10),    # Right Shoulder -> Right Elbow -> Right Wrist
    (6, 12), (12, 14), (14, 16) # Right Shoulder -> Right Hip -> Right Knee -> Right Ankle
]

MID_BODY_CONNECTIONS = [
    (5, 6),             # Left Shoulder to Right Shoulder
]


def draw_3d_features(image, kp_set, bbox):
    x1, y1, x2, y2 = map(int, bbox)

    # Extract body keypoints
    nose = kp_set[0]
    l_sh, r_sh = kp_set[5], kp_set[6]
    l_hp, r_hp = kp_set[11], kp_set[12]

    required_kps = np.vstack([nose, l_sh, r_sh, l_hp, r_hp])
    if np.any(required_kps == 0):
        return

    mid_sh = (l_sh + r_sh) / 2.0
    mid_hp = (l_hp + r_hp) / 2.0
    center = mid_hp.astype(int)
    # center = ((mid_sh + mid_hp) / 2.0).astype(int)



    shoulder_vec = r_sh - l_sh 
    shoulder_width = np.linalg.norm(shoulder_vec) + 1e-6

    roll_ = np.arctan2(shoulder_vec[1], shoulder_vec[0])
    yaw = np.arctan2(nose[0] - mid_sh[0], shoulder_width)
    spine_vec = mid_hp - mid_sh
    pitch = np.arctan2(spine_vec[1], spine_vec[0]) - (np.pi / 2)
    # pitch = np.arctan2(mid_sh[1] - nose[1], shoulder_width)



    roll = 0
    # yaw = np.deg2rad(-15)
    yaw = np.deg2rad(-15)+ yaw 
    # pitch = 0

    roll_deg = np.degrees(roll) 
    # pitch_deg = np.degrees(np.clip(pitch, -60.0 * np.pi / 180.0, 60.0 * np.pi / 180.0))
    # yaw_deg = np.degrees(np.clip(yaw * 1.2, -70.0 * np.pi / 180.0, 70.0 * np.pi / 180.0))
    pitch_deg = np.degrees(pitch)
    yaw_deg = np.degrees(yaw)





    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(pitch), -np.sin(pitch)],
        [0, np.sin(pitch), np.cos(pitch)]
    ])
    Ry = np.array([
        [np.cos(yaw), 0, np.sin(yaw)],
        [0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])
    Rz = np.array([
        [np.cos(roll), -np.sin(roll), 0],
        [np.sin(roll), np.cos(roll), 0],
        [0, 0, 1]
    ])
    R = Rz @ Ry @ Rx

    box_w = x2 - x1
    box_h = y2 - y1
    box_d = max(int(box_w * 0.8), 20)

    half_w = box_w / 2.0
    half_h = box_h / 2.0
    half_d = box_d / 2.0

    corners = np.array([
        [-half_w, -half_h, -half_d],
        [half_w, -half_h, -half_d],
        [half_w, half_h, -half_d],
        [-half_w, half_h, -half_d],
        [-half_w, -half_h, half_d],
        [half_w, -half_h, half_d],
        [half_w, half_h, half_d],
        [-half_w, half_h, half_d],
    ])

    rotated = corners @ R.T
    # Instead of static constants, use a ratio of the depth
    depth_factor = box_d / 500.0 

    proj = rotated.copy()
    proj[:, 0] += rotated[:, 2] * depth_factor # X shear
    proj[:, 1] -= rotated[:, 2] * (depth_factor * 0.5) # Y shear
    proj[:, :2] += center

    corners_2d = proj[:, :2].astype(int)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    for a, b in edges:
        cv2.line(image, tuple(corners_2d[a]), tuple(corners_2d[b]), (0, 255, 0), 2)

    axis_scale = int(box_w * 0.25)
    x_axis = (R @ np.array([axis_scale, 0.0, 0.0]))
    y_axis = (R @ np.array([0.0, axis_scale, 0.0]))
    z_axis = (R @ np.array([0.0, 0.0, axis_scale]))


    x_end = (center + np.array([x_axis[0], x_axis[1]]) + np.array([x_axis[2] * 0.35, -x_axis[2] * 0.18])).astype(int)
    y_end = (center + np.array([y_axis[0], y_axis[1]]) + np.array([y_axis[2] * 0.35, -y_axis[2] * 0.18])).astype(int)
    z_end = (center + np.array([z_axis[0], z_axis[1]]) + np.array([z_axis[2] * 0.35, -z_axis[2] * 0.18])).astype(int)

    # print(center, y_end)

    cv2.line(image, tuple(center), tuple(x_end), (0, 0, 255), 3)
    cv2.line(image, tuple(center), tuple(y_end), (0, 255, 0), 3)
    cv2.line(image, tuple(center), tuple(z_end), (255, 0, 0), 3)
    # # Display Euler angles
    # text_x = center[0] + 10
    # text_y = center[1] - 40

    # cv2.putText(
    #     image,
    #     f"Roll : {roll:.1f}°",
    #     (text_x, text_y),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     0.5,
    #     (0, 0, 255),
    #     2,
    # )

    # cv2.putText(
    #     image,
    #     f"Pitch: {pitch:.1f}°",
    #     (text_x, text_y + 20),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     0.5,
    #     (0, 255, 0),
    #     2,
    # )

    # cv2.putText(
    #     image,
    #     f"Yaw  : {yaw:.1f}°",
    #     (text_x, text_y + 40),
    #     cv2.FONT_HERSHEY_SIMPLEX,
    #     0.5,
    #     (255, 0, 0),
    #     2,
    # )

    angle_text = f'R:{roll_:.1f} P:{pitch_deg:.1f} Y:{yaw_deg:.1f}'
    cv2.putText(image, angle_text, (center[0] - 70, center[1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)




def process(image, frame_id, track=False, max_persons=100):
    if track:
        results = model.track(image, imgsz=640*1, verbose=False, device=0, persist=True, tracker="bytetrack.yaml")

        for predictions in results:
            if predictions is None or predictions.boxes is None or predictions.boxes.id is None:
                continue

            if predictions.keypoints is not None:
                boxes = predictions.boxes
                keypoints_all = predictions.keypoints.xy  # list of keypoints arrays
                ids = predictions.boxes.id
                confs = predictions.boxes.conf

                # LIMIT the number of persons
                total_persons = len(boxes)
                persons_to_process = total_persons if max_persons is None else min(max_persons, total_persons)

                for idx in range(persons_to_process):
                    # bbox = boxes.xyxy[idx]
                    # kp_set = keypoints_all[idx]
                    bbox = boxes.xyxy[idx].detach().cpu().numpy()
                    kp_set = keypoints_all[idx].detach().cpu().numpy()
                    id_ = ids[idx]
                    conf = confs[idx]

                    # Draw keypoints
                    for kp in kp_set:
                        if int(kp[0]) == 0 and int(kp[1]) == 0:
                            continue
                        cv2.circle(image, (int(kp[0]), int(kp[1])), 2, (255, 255, 255), -1)
                        cv2.circle(image, (int(kp[0]), int(kp[1])), 7, (255, 255, 255), 1)

                    # Draw body connections
                    def draw_connections(connections, color):
                        for connection in connections:
                            start_idx, end_idx = connection
                            if start_idx < len(kp_set) and end_idx < len(kp_set):
                                x1, y1 = int(kp_set[start_idx][0]), int(kp_set[start_idx][1])
                                x2, y2 = int(kp_set[end_idx][0]), int(kp_set[end_idx][1])
                                if (x1, y1) != (0, 0) and (x2, y2) != (0, 0):
                                    cv2.line(image, (x1, y1), (x2, y2), color, 2)

                    draw_connections(LEFT_BODY_CONNECTIONS, (0, 255, 0))   # Green
                    draw_connections(RIGHT_BODY_CONNECTIONS, (0, 0, 255))  # Red
                    draw_connections(MID_BODY_CONNECTIONS, (255, 0, 0))    # Blue

                    draw_3d_features(image, kp_set, bbox)


                    # # Draw bounding box
                    # cv2.rectangle(image, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), (0, 0, 225), 2)
                    # label = f'Person {int(id_)} {conf * 100:.2f}%'
                    # text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    # dim, baseline = text_size[0], text_size[1]
                    # if max_persons > 1:
                    #     cv2.rectangle(image, (int(bbox[0]), int(bbox[1])), (int(bbox[0]) + dim[0], int(bbox[1]) - dim[1] - baseline), (30, 30, 30), cv2.FILLED)
                    #     cv2.putText(image, label, (int(bbox[0]), int(bbox[1]) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

    return image



if __name__ == '__main__':
    # cap = cv2.VideoCapture(0)
    cap = cv2.VideoCapture( 'inputs/trimmedVideo_720p.mp4')
    frame_width, frame_height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_width, frame_height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('outputs/output_yolo-pose.mp4', fourcc, 30, (frame_width, frame_height))

    
    if not cap.isOpened():
        print("Error: Could not open video file.")
        exit()
    
    frame_id, start_time, fps = 0, time.time(), ""
    
    while True:
        frame_id += 1
        ret, frame = cap.read()
        frame = cv2.resize(frame, (frame_width, frame_height))
        if not ret:
            break

        frame2 = frame.copy()
        frame = process(frame, frame_id, track=True)
        
        # Calculate FPS
        if frame_id % 10 == 0:
            elapsed_time = time.time() - start_time
            fps = f'FPS: {10 / elapsed_time:.2f}'
            start_time = time.time()
        
        # Display FPS and Frame ID
        text = f'{fps} | Frame: {frame_id}'
        # cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow("YOLO Object Tracking", frame)
        out.write(frame)

        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # # Save annotations to JSON
    # with open("output_video_3.json", "w") as f:
    #     json.dump(annotations, f, indent=4)
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
