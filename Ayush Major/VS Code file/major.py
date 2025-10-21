"""
Requirements (install once):
    pip install opencv-python mediapipe numpy

Run:
    python safedrive_ear_segmented.py
Quit:
    Press 'q' in the video window
"""

import cv2
import time
import os
import math
import numpy as np
from collections import deque
import mediapipe as mp

# -------------------- PARAMETERS --------------------
# Temporal logic (your optimized plan)
SEGMENT_LENGTH_SEC = 5        # window length
SAMPLE_FPS = 5                # process N frames/sec only
OVERLAP = 0.5                 # 50% overlap -> stride = 2.5s
DROWSY_THRESHOLD_PERCENT = 40 # % of sampled frames in a segment that are drowsy

# Per-frame drowsy rule (EAR threshold)
EYE_AR_THRESH = 0.25          # eyes "closed" if EAR below this

# Clip saving
SAVE_CLIP_SEC = 5
OUTPUT_DIR = "drowsy_clips"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Drawing & UI
SHOW_LANDMARKS = True
FONT = cv2.FONT_HERSHEY_SIMPLEX


# -------------------- EAR CALC --------------------
# Using MediaPipe Face Mesh indices for eyes (6-point EAR like dlib style)
# Reference indices commonly used:
# Left eye: 33, 160, 158, 133, 153, 144
# Right eye: 362, 385, 387, 263, 373, 380
LEFT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

def euclidean(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def eye_aspect_ratio(eye_pts):
    # eye_pts: list of 6 (x, y) points: [p0, p1, p2, p3, p4, p5]
    A = euclidean(eye_pts[1], eye_pts[5])
    B = euclidean(eye_pts[2], eye_pts[4])
    C = euclidean(eye_pts[0], eye_pts[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)


# -------------------- MEDIAPIPE SETUP --------------------
mp_drawing = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles
mp_face     = mp.solutions.face_mesh

# Keep FaceMesh outside the loop for performance
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,          # better iris/eye landmarks
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -------------------- CAMERA --------------------
cap = cv2.VideoCapture(0)  # change index if you have multiple cameras

# Some webcams return 0 for FPS; default to 30 if so
fps_read = cap.get(cv2.CAP_PROP_FPS)
fps = int(fps_read) if fps_read and fps_read > 0 else 30

frame_width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)  or 640)
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

frames_per_segment = int(SEGMENT_LENGTH_SEC * fps)
stride_frames      = max(1, int(frames_per_segment * (1 - OVERLAP)))
frame_interval     = max(1, int(fps / SAMPLE_FPS))     # sample every Nth frame

# Buffers
clip_buffer       = deque(maxlen=SAVE_CLIP_SEC * fps)    # store last N seconds for saving
sample_flags      = deque(maxlen=frames_per_segment)     # 1 if this frame was sampled, else 0
drowsy_flags      = deque(maxlen=frames_per_segment)     # 1 if sampled+EAR<th, else 0
since_last_eval   = 0

# Recording state
recording_active        = False
rec_writer              = None
rec_frames_remaining    = 0

print(f"[INFO] Webcam FPS: {fps} | Segment: {frames_per_segment} frames "
      f"| Stride: {stride_frames} frames | Sampling interval: {frame_interval}")

print("[INFO] Starting video stream... Press 'q' to quit.")

# -------------------- MAIN LOOP --------------------
frame_count = 0
last_ratio_display = 0.0
alert_display_cooldown = 0  # frames to keep the ALERT text visible

while True:
    ok, frame = cap.read()
    if not ok:
        print("[WARN] Camera frame not received. Exiting.")
        break

    frame_count += 1
    clip_buffer.append(frame.copy())

    # Convert to RGB for MediaPipe
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    # Default values
    ear = None
    is_sampled = (frame_count % frame_interval == 0)
    is_drowsy_frame = 0

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        # Convert normalized landmarks to pixel coords
        h, w, _ = frame.shape
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]

        # Extract eye points for EAR
        left_eye_pts  = [pts[i] for i in LEFT_EYE_IDX]
        right_eye_pts = [pts[i] for i in RIGHT_EYE_IDX]
        ear_left  = eye_aspect_ratio(left_eye_pts)
        ear_right = eye_aspect_ratio(right_eye_pts)
        ear = (ear_left + ear_right) / 2.0

        # Draw landmarks (optional)
        if SHOW_LANDMARKS:
            for p in left_eye_pts + right_eye_pts:
                cv2.circle(frame, p, 1, (0, 255, 0), -1)

        # Evaluate per sampled frame
        if is_sampled and ear is not None and ear < EYE_AR_THRESH:
            is_drowsy_frame = 1

    # Update deques (keep size = frames_per_segment automatically)
    sample_flags.append(1 if is_sampled else 0)
    drowsy_flags.append(1 if is_drowsy_frame else 0)

    # Segment evaluation based on stride
    since_last_eval += 1
    if len(sample_flags) == frames_per_segment and since_last_eval >= stride_frames:
        total_sampled = int(np.sum(sample_flags))
        drowsy_count  = int(np.sum(drowsy_flags))
        ratio = (100.0 * drowsy_count / total_sampled) if total_sampled > 0 else 0.0
        last_ratio_display = ratio
        since_last_eval = 0  # reset stride counter

        if ratio >= DROWSY_THRESHOLD_PERCENT:
            # Trigger alert state for a short time
            alert_display_cooldown = int(1.5 * fps)  # keep alert text for ~1.5 sec

            # Start recording if not already
            if not recording_active:
                ts = int(time.time())
                out_path = os.path.join(OUTPUT_DIR, f"drowsy_{ts}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                rec_writer = cv2.VideoWriter(out_path, fourcc, fps, (frame_width, frame_height))

                # Write pre-event frames
                for f in clip_buffer:
                    rec_writer.write(f)

                # Continue writing next SAVE_CLIP_SEC seconds
                recording_active = True
                rec_frames_remaining = SAVE_CLIP_SEC * fps
                print(f"[ALERT] Drowsiness detected! {ratio:.1f}% sampled frames drowsy. Saving clip -> {out_path}")

    # If currently recording, append current frame
    if recording_active:
        rec_writer.write(frame)
        rec_frames_remaining -= 1
        if rec_frames_remaining <= 0:
            recording_active = False
            rec_writer.release()
            rec_writer = None
            print("[INFO] Clip saved.")

    # -------------------- UI OVERLAYS --------------------
    # Show EAR (if available)
    if ear is not None:
        cv2.putText(frame, f"EAR: {ear:.3f}", (10, 30), FONT, 0.8, (0, 255, 0), 2)

    # Show last computed segment ratio
    cv2.putText(frame, f"Seg drowsy%: {last_ratio_display:.1f}", (10, 60), FONT, 0.8, (255, 255, 0), 2)

    # Show alert text if in cooldown
    if alert_display_cooldown > 0:
        cv2.putText(frame, "DROWSINESS ALERT!", (10, 100), FONT, 1.2, (0, 0, 255), 3)
        alert_display_cooldown -= 1

    # Hints
    cv2.putText(frame, "Press 'q' to quit", (10, frame_height - 10), FONT, 0.6, (200, 200, 200), 1)

    # Display
    cv2.imshow("SafeDrive - Drowsiness Detection (MediaPipe EAR)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------- CLEANUP --------------------
cap.release()
if rec_writer is not None:
    rec_writer.release()
cv2.destroyAllWindows()
face_mesh.close()
print("[INFO] Shutdown complete.")
