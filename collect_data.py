"""Webcam landmark collection tool for static ASL signs (A-Z excluding J and Z, plus space/del)."""

import csv
import time
from typing import Dict, Optional

import cv2
import mediapipe as mp

from config import (
    CAMERA_INDEX,
    CLASSES,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LANDMARKS_CSV_PATH,
    MP_MAX_NUM_HANDS,
    MP_MIN_DETECTION_CONFIDENCE,
    MP_MIN_TRACKING_CONFIDENCE,
    RECORD_HOLD_GRACE_SECONDS,
    STATIC_LETTERS,
    TARGET_SAMPLES_PER_CLASS,
)
from utils import (
    draw_text_with_bg,
    ensure_directories,
    extract_features_from_mediapipe,
    get_csv_columns,
    load_class_counts,
)


def key_to_class(key_code: int) -> Optional[str]:
    """Map a keyboard key code to a valid target class name, or None if unmapped."""
    if key_code == ord("1"):
        return "space"
    if key_code == ord("2"):
        return "del"

    if 0 <= key_code <= 255:
        char = chr(key_code).upper()
        if char in STATIC_LETTERS:
            return char
    return None


def main() -> None:
    """Run the interactive webcam data collection loop and append landmarks to CSV."""
    ensure_directories()

    # Initialize CSV with header if it does not exist or is empty
    write_header = not LANDMARKS_CSV_PATH.exists() or LANDMARKS_CSV_PATH.stat().st_size == 0
    class_counts: Dict[str, int] = load_class_counts(LANDMARKS_CSV_PATH)
    session_counts: Dict[str, int] = {label: 0 for label in CLASSES}

    selected_class: str = STATIC_LETTERS[0]  # Default to 'A'
    hands_free_recording: bool = False
    last_space_press_time: float = 0.0

    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            f"Installed mediapipe ({getattr(mp, '__version__', 'unknown')}) lacks mp.solutions. "
            "Run with the project venv (mediapipe==0.10.14): venv/bin/python collect_data.py"
        )

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    cap: Optional[cv2.VideoCapture] = None
    hands = None

    try:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open webcam (camera index {CAMERA_INDEX}). "
                "Check camera permissions and ensure no other app is using it."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MP_MAX_NUM_HANDS,
            min_detection_confidence=MP_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MP_MIN_TRACKING_CONFIDENCE,
        )

        with open(LANDMARKS_CSV_PATH, mode="a", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            if write_header:
                writer.writerow(get_csv_columns())
                csv_file.flush()

            print("Data collection started.")
            print("Controls: A-Z (except J, Z), 1=space, 2=del | Hold SPACE or press ENTER to record | ESC or 0=Quit")

            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Warning: Failed to read frame from webcam. Retrying...")
                    continue

                # Mirror view so it matches the live app.py perspective
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False
                results = hands.process(rgb_frame)
                rgb_frame.flags.writeable = True

                now = time.time()
                is_holding_space = (now - last_space_press_time) < RECORD_HOLD_GRACE_SECONDS
                is_recording = hands_free_recording or is_holding_space

                hand_detected = bool(results.multi_hand_landmarks and results.multi_handedness)

                if hand_detected:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    handedness = results.multi_handedness[0].classification[0].label

                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style(),
                    )

                    if is_recording:
                        features = extract_features_from_mediapipe(hand_landmarks, handedness)
                        writer.writerow([selected_class] + features.tolist())
                        class_counts[selected_class] = class_counts.get(selected_class, 0) + 1
                        session_counts[selected_class] = session_counts.get(selected_class, 0) + 1
                else:
                    draw_text_with_bg(
                        frame,
                        "No hand detected - show hand clearly in frame",
                        (15, 115),
                        font_scale=0.6,
                        text_color=(0, 200, 255),
                    )

                # UI overlay: class counter, recording state, variation tip, controls
                total_for_class = class_counts.get(selected_class, 0)
                session_for_class = session_counts.get(selected_class, 0)

                status_text = (
                    f"RECORDING [{selected_class}]"
                    if is_recording
                    else f"Selected: [{selected_class}] (Paused)"
                )
                status_color = (0, 255, 120) if is_recording else (255, 255, 255)
                draw_text_with_bg(frame, status_text, (15, 32), font_scale=0.8, text_color=status_color)

                counter_text = (
                    f"Samples for '{selected_class}': {total_for_class} / {TARGET_SAMPLES_PER_CLASS} "
                    f"(+{session_for_class} session)"
                )
                draw_text_with_bg(frame, counter_text, (15, 72), font_scale=0.65, text_color=(255, 230, 120))

                # Encourage data variation on screen
                draw_text_with_bg(
                    frame,
                    "TIP: Slightly move, rotate hand, vary distance & lighting while recording!",
                    (15, FRAME_HEIGHT - 50),
                    font_scale=0.5,
                    text_color=(180, 255, 255),
                )
                draw_text_with_bg(
                    frame,
                    "Keys: A-Z (no J,Z) | 1=space | 2=del | Hold SPACE or ENTER=Record | ESC or 0=Quit",
                    (15, FRAME_HEIGHT - 18),
                    font_scale=0.45,
                    text_color=(220, 220, 220),
                )

                cv2.imshow("Sign Translator - Data Collection", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("0"):  # ESC or '0' quits (so 'q' can select letter Q)
                    csv_file.flush()
                    break
                elif key == ord(" "):
                    last_space_press_time = time.time()
                elif key in (13, 10):  # ENTER toggles hands-free recording
                    hands_free_recording = not hands_free_recording
                    csv_file.flush()
                elif key != 255:
                    mapped_class = key_to_class(key)
                    if mapped_class is not None:
                        selected_class = mapped_class
                        hands_free_recording = False
                        csv_file.flush()

    except Exception as exc:
        print(f"Error during data collection: {exc}")
    finally:
        if hands is not None:
            hands.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print(f"Saved landmarks to {LANDMARKS_CSV_PATH}")


if __name__ == "__main__":
    main()
