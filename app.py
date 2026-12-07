"""Real-time offline Sign Language Translator using MediaPipe Hands and OpenCV."""

import time
from typing import Optional

import cv2
import joblib
import mediapipe as mp
import numpy as np

from config import (
    CAMERA_INDEX,
    CONFIDENCE_THRESHOLD,
    COOLDOWN_SECONDS,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LABEL_ENCODER_PATH,
    MODEL_PATH,
    MP_MAX_NUM_HANDS,
    MP_MIN_DETECTION_CONFIDENCE,
    MP_MIN_TRACKING_CONFIDENCE,
    STABLE_FRAMES,
)
from utils import draw_text_with_bg, extract_features_from_mediapipe


def load_artifacts():
    """Load the trained scikit-learn classifier and label encoder from disk."""
    if not MODEL_PATH.exists() or not LABEL_ENCODER_PATH.exists():
        raise FileNotFoundError(
            f"Trained model files not found in '{MODEL_PATH.parent}'. "
            "Run collect_data.py and train_model.py first."
        )
    model = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, label_encoder


def draw_stability_bar(
    frame: np.ndarray,
    stability_count: int,
    required_frames: int,
    origin: tuple[int, int] = (15, 86),
    width: int = 240,
    height: int = 16,
) -> None:
    """Draw a visual progress bar showing consecutive stable frames above threshold."""
    x, y = origin
    progress = min(1.0, stability_count / max(1, required_frames))
    fill_w = int(width * progress)

    cv2.rectangle(frame, (x, y), (x + width, y + height), (60, 60, 60), cv2.FILLED)
    bar_color = (0, 220, 100) if progress >= 1.0 else (0, 190, 255)
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + height), bar_color, cv2.FILLED)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (200, 200, 200), 1)
    cv2.putText(
        frame,
        f"Stability: {stability_count}/{required_frames}",
        (x + width + 10, y + height - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    """Run the real-time webcam sign language translation loop."""
    model, label_encoder = load_artifacts()

    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            f"Installed mediapipe ({getattr(mp, '__version__', 'unknown')}) lacks mp.solutions. "
            "Run with the project venv (mediapipe==0.10.14): venv/bin/python app.py"
        )

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    text_buffer: str = ""
    candidate_label: Optional[str] = None
    stability_count: int = 0
    last_confirmed_label: Optional[str] = None
    last_confirm_time: float = 0.0

    prev_time: float = time.perf_counter()
    fps_ema: float = 0.0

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

        print("Live Sign Language Translator started. Press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Failed to grab frame from webcam.")
                continue

            # Mirrored selfie view
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            now_perf = time.perf_counter()
            dt = max(1e-6, now_perf - prev_time)
            prev_time = now_perf
            instant_fps = 1.0 / dt
            fps_ema = instant_fps if fps_ema == 0.0 else (0.9 * fps_ema + 0.1 * instant_fps)

            now_wall = time.time()

            # Requirement 7: No hand detected -> show message, clear stability & repeat lock
            if not results.multi_hand_landmarks or not results.multi_handedness:
                candidate_label = None
                stability_count = 0
                last_confirmed_label = None

                draw_text_with_bg(
                    frame,
                    "No hand detected",
                    (15, 42),
                    font_scale=0.85,
                    text_color=(100, 180, 255),
                )
            else:
                hand_landmarks = results.multi_hand_landmarks[0]
                handedness = results.multi_handedness[0].classification[0].label

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                # Same preprocessing function used during data collection/training
                features = extract_features_from_mediapipe(hand_landmarks, handedness)
                probs = model.predict_proba(features.reshape(1, -1))[0]
                best_idx = int(np.argmax(probs))
                confidence = float(probs[best_idx])
                predicted_label = str(label_encoder.inverse_transform([best_idx])[0])

                # Requirement 5 (CONFIDENCE RULE): never output or display guesses < 0.80
                if confidence < CONFIDENCE_THRESHOLD:
                    candidate_label = None
                    stability_count = 0
                    draw_text_with_bg(
                        frame,
                        "Detecting...",
                        (15, 42),
                        font_scale=0.85,
                        text_color=(0, 215, 255),
                    )
                else:
                    # Above threshold: display predicted sign and confidence %
                    draw_text_with_bg(
                        frame,
                        f"Sign: {predicted_label}  ({confidence * 100:.1f}%)",
                        (15, 42),
                        font_scale=0.9,
                        text_color=(0, 255, 130),
                    )

                    # Requirement 6 (STABILITY RULE): consecutive frames above threshold
                    if predicted_label == candidate_label:
                        stability_count += 1
                    else:
                        candidate_label = predicted_label
                        stability_count = 1

                    # Confirm letter only after STABLE_FRAMES, cooldown, and hand change/removal
                    if stability_count >= STABLE_FRAMES:
                        cooldown_elapsed = (now_wall - last_confirm_time) >= COOLDOWN_SECONDS
                        if predicted_label != last_confirmed_label and cooldown_elapsed:
                            if predicted_label == "space":
                                text_buffer += " "
                            elif predicted_label == "del":
                                text_buffer = text_buffer[:-1]
                            else:
                                text_buffer += predicted_label

                            last_confirmed_label = predicted_label
                            last_confirm_time = now_wall
                            stability_count = 0

                draw_stability_bar(frame, stability_count, STABLE_FRAMES)

            # FPS display (top-right)
            draw_text_with_bg(
                frame,
                f"FPS: {fps_ema:.1f}",
                (FRAME_WIDTH - 130, 35),
                font_scale=0.65,
                text_color=(255, 255, 255),
            )

            # Accumulated text buffer banner (bottom)
            display_text = text_buffer[-38:] if len(text_buffer) > 38 else text_buffer
            draw_text_with_bg(
                frame,
                f"Text: {display_text}_",
                (15, FRAME_HEIGHT - 50),
                font_scale=0.8,
                text_color=(255, 255, 255),
                bg_color=(20, 20, 20),
            )
            draw_text_with_bg(
                frame,
                "Keys: [C] Clear  |  [B] Backspace  |  [Q] Quit",
                (15, FRAME_HEIGHT - 16),
                font_scale=0.52,
                text_color=(210, 210, 210),
            )

            cv2.imshow("Real-Time Sign Language Translator (Phase 1)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # 'q' or ESC
                break
            elif key == ord("c"):
                text_buffer = ""
                last_confirmed_label = None
            elif key == ord("b"):
                text_buffer = text_buffer[:-1]

    except Exception as exc:
        print(f"Error in live translator: {exc}")
    finally:
        if hands is not None:
            hands.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
