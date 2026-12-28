import math
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pygame

# 1. Initialize Pygame Audio & Pre-generate Seamless Looping Chords
pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
pygame.mixer.set_num_channels(16)

def create_chord_tone(frequencies, volume=0.45):
    """Synthesizes a multi-note chord that loops seamlessly without clicks."""
    sample_rate = 44100
    duration = 1.0
    num_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, num_samples, endpoint=False)

    combined_wave = np.zeros(num_samples, dtype=np.float64)

    for freq in frequencies:
        exact_freq = round(freq)
        note_wave = (
            0.80 * np.sin(2 * np.pi * exact_freq * t)
            + 0.20 * np.sin(2 * np.pi * (exact_freq * 2) * t)
        )
        combined_wave += note_wave

    combined_wave /= len(frequencies)

    audio = (combined_wave * volume * 32767).astype(np.int16)
    stereo_audio = np.column_stack((audio, audio))
    return pygame.sndarray.make_sound(stereo_audio)

F = {
    "E3": 164.81, "F3": 174.61, "G3": 196.00, "G#3": 207.65, "A3": 220.00, "B3": 246.94,
    "C4": 261.63, "C#4": 277.18, "D4": 293.66, "D#4": 311.13, "E4": 329.63,
    "F4": 349.23, "F#4": 369.99, "G4": 392.00, "G#4": 415.30, "A4": 440.00,
    "Bb4": 466.16, "B4": 493.88,
    "C5": 523.25, "C#5": 554.37, "D5": 587.33, "E5": 659.25, "F5": 698.46, "G5": 783.99,
}

CHORDS = [
    ("A",   create_chord_tone([F["A3"], F["C#4"], F["E4"], F["A4"]])),
    ("Am",  create_chord_tone([F["A3"], F["C4"],  F["E4"], F["A4"]])),
    ("A7",  create_chord_tone([F["A3"], F["C#4"], F["E4"], F["G4"]])),
    ("Bm",  create_chord_tone([F["B3"], F["D4"],  F["F#4"], F["B4"]])),
    ("B7",  create_chord_tone([F["B3"], F["D#4"], F["F#4"], F["A4"]])),
    ("C",   create_chord_tone([F["C4"], F["E4"],  F["G4"], F["C5"]])),
    ("C7",  create_chord_tone([F["C4"], F["E4"],  F["G4"], F["Bb4"]])),
    ("D",   create_chord_tone([F["D4"], F["F#4"], F["A4"], F["D5"]])),
    ("Dm",  create_chord_tone([F["D4"], F["F4"],  F["A4"], F["D5"]])),
    ("D7",  create_chord_tone([F["D4"], F["F#4"], F["A4"], F["C5"]])),
    ("E",   create_chord_tone([F["E3"], F["G#3"], F["B3"], F["E4"]])),
    ("Em",  create_chord_tone([F["E3"], F["G3"],  F["B3"], F["E4"]])),
    ("E7",  create_chord_tone([F["E3"], F["G#3"], F["B3"], F["D4"]])),
    ("F",   create_chord_tone([F["F3"], F["A3"],  F["C4"], F["F4"]])),
    ("G",   create_chord_tone([F["G3"], F["B3"],  F["D4"], F["G4"]])),
    ("G7",  create_chord_tone([F["G3"], F["B3"],  F["D4"], F["F4"]])),
]

NUM_CUTS = len(CHORDS)

# 2. Setup MediaPipe HandLandmarker for 2 Hands
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
detector = vision.HandLandmarker.create_from_options(options)

HANDS = {
    "Left": {"color": (255, 165, 0), "last_note": -1, "channel": pygame.mixer.Channel(0)},
    "Right": {"color": (0, 0, 255), "last_note": -1, "channel": pygame.mixer.Channel(1)},
}

def is_index_extended(hand_landmarks):
    """Returns True when the index finger is extended (pointing or open hand), False when curled into a fist."""
    wrist = hand_landmarks[0]
    index_pip = hand_landmarks[6]
    index_tip = hand_landmarks[8]

    dist_wrist_to_pip = math.hypot(index_pip.x - wrist.x, index_pip.y - wrist.y)
    dist_wrist_to_tip = math.hypot(index_tip.x - wrist.x, index_tip.y - wrist.y)

    return dist_wrist_to_tip > (dist_wrist_to_pip * 1.15)

def build_wheel_polygons(cx, cy, inner_r, outer_r, num_cuts=16, gap_deg=3.0, arc_steps=12):
    wedges = []
    step_deg = 360.0 / num_cuts

    for i in range(num_cuts):
        start_deg = -90.0 + i * step_deg + (gap_deg / 2.0)
        end_deg = -90.0 + (i + 1) * step_deg - (gap_deg / 2.0)
        mid_deg = (start_deg + end_deg) / 2.0

        angles = np.linspace(math.radians(start_deg), math.radians(end_deg), arc_steps)

        outer_pts = [
            (int(cx + outer_r * math.cos(a)), int(cy + outer_r * math.sin(a)))
            for a in angles
        ]
        inner_pts = [
            (int(cx + inner_r * math.cos(a)), int(cy + inner_r * math.sin(a)))
            for a in reversed(angles)
        ]

        poly = np.array(outer_pts + inner_pts, dtype=np.int32)

        label_r = (inner_r + outer_r) * 0.54
        lx = int(cx + label_r * math.cos(math.radians(mid_deg)))
        ly = int(cy + label_r * math.sin(math.radians(mid_deg)))

        wedges.append((poly, (lx, ly)))
    return wedges

# 3. Open Webcam at Its Original Default Resolution & Window Ratio
cap = cv2.VideoCapture(0)
WINDOW_NAME = "Piano Bruh - 16-Cut Basic Chords Wheel"

wheel_wedges = None
cached_size = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Scale the wheel automatically to fit the webcam's native resolution
    center_x, center_y = w // 2, h // 2
    min_dim = min(w, h)
    outer_radius = int(min_dim * 0.42)
    inner_radius = int(outer_radius * 0.37)
    scale = outer_radius / 450.0

    if cached_size != (w, h):
        wheel_wedges = build_wheel_polygons(center_x, center_y, inner_radius, outer_radius, NUM_CUTS)
        cached_size = (w, h)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    detection_result = detector.detect(mp_image)

    active_keys = set()
    detected_hands = set()
    fingertip_points = []

    if detection_result.hand_landmarks and detection_result.handedness:
        for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
            hand_label = detection_result.handedness[idx][0].category_name
            if hand_label not in HANDS:
                continue

            detected_hands.add(hand_label)
            hand_data = HANDS[hand_label]

            index_tip = hand_landmarks[8]
            fx, fy = int(index_tip.x * w), int(index_tip.y * h)

            pointing = is_index_extended(hand_landmarks)
            fingertip_points.append((fx, fy, hand_label, hand_data["color"], pointing))

            dx = fx - center_x
            dy = fy - center_y
            dist = math.hypot(dx, dy)

            current_chord = -1
            if pointing and (inner_radius <= dist <= outer_radius):
                angle_deg = (math.degrees(math.atan2(dy, dx)) + 90.0) % 360.0
                current_chord = int(angle_deg // (360.0 / NUM_CUTS)) % NUM_CUTS
                active_keys.add(current_chord)

            if current_chord != hand_data["last_note"]:
                if current_chord == -1:
                    hand_data["channel"].fadeout(120)
                else:
                    hand_data["channel"].play(CHORDS[current_chord][1], loops=-1, fade_ms=30)
                hand_data["last_note"] = current_chord

    for label, hand_data in HANDS.items():
        if label not in detected_hands and hand_data["last_note"] != -1:
            hand_data["channel"].fadeout(120)
            hand_data["last_note"] = -1

    # 4. Draw Transparent 16-Cut Circular Wheel
    if active_keys:
        overlay = frame.copy()
        for i in active_keys:
            poly, _ = wheel_wedges[i]
            cv2.fillPoly(overlay, [poly], (210, 210, 210))
        cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)

    chord_font_scale = max(0.42, 0.85 * scale)
    for i, (poly, (lx, ly)) in enumerate(wheel_wedges):
        is_active = i in active_keys
        border_color = (0, 255, 180) if is_active else (240, 240, 240)
        border_thickness = 2 if is_active else 1
        cv2.polylines(frame, [poly], isClosed=True, color=border_color, thickness=border_thickness, lineType=cv2.LINE_AA)

        chord_name = CHORDS[i][0]
        text_size = cv2.getTextSize(chord_name, cv2.FONT_HERSHEY_SIMPLEX, chord_font_scale, 2)[0]
        tx = lx - text_size[0] // 2
        ty = ly + text_size[1] // 2

        cv2.putText(frame, chord_name, (tx + 1, ty + 1), cv2.FONT_HERSHEY_SIMPLEX, chord_font_scale, (20, 20, 20), 2, cv2.LINE_AA)
        text_color = (0, 255, 180) if is_active else (255, 255, 255)
        cv2.putText(frame, chord_name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, chord_font_scale, text_color, 1, cv2.LINE_AA)

    # 5. Draw Center Label ("Piano Bruh") scaled to the default window
    center_font_scale = max(0.6, 1.4 * scale)
    for text, y_offset in [("Piano", -int(12 * scale)), ("Bruh", int(42 * scale))]:
        t_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, center_font_scale, 2)[0]
        x_pos = center_x - t_size[0] // 2
        y_pos = center_y + y_offset
        cv2.putText(frame, text, (x_pos + 1, y_pos + 1), cv2.FONT_HERSHEY_DUPLEX, center_font_scale, (20, 20, 20), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x_pos, y_pos), cv2.FONT_HERSHEY_DUPLEX, center_font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    # 6. Draw Fingertip Indicator (Solid dot = Playing/Pointing, Hollow ring = Fist/Muted)
    dot_r = max(8, int(18 * scale))
    for fx, fy, label, color, pointing in fingertip_points:
        if pointing:
            cv2.circle(frame, (fx, fy), dot_r, color, -1)
            cv2.circle(frame, (fx, fy), dot_r + 2, (255, 255, 255), 1)
        else:
            cv2.circle(frame, (fx, fy), dot_r, (160, 160, 160), 2)
        cv2.putText(frame, label[0], (fx - 6, fy - dot_r - 6), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, 0.9 * scale), color if pointing else (180, 180, 180), 2)

    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()
