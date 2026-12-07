# Real-Time Sign Language Translator (Phase 1)

An offline, real-time American Sign Language (ASL) fingerspelling translator built with **OpenCV**, **MediaPipe Hands**, and **scikit-learn**. Runs completely locally with no external APIs or cloud services.

## Highlights
- **100% Offline & Real-Time:** Runs at 15+ FPS on a standard laptop CPU (`640x480` mirrored webcam feed).
- **Landmark-Based Features (No Raw Image Training):** Extracts 21 3D hand landmarks `(x, y, z)` per hand using MediaPipe Hands (`63` features per sample).
- **Pose-Invariant Normalization:** Translates the wrist (`landmark 0`) to the origin `(0, 0, 0)`, mirrors left-hand `x`-coordinates so one model works for both hands, and scales by max distance from the wrist for size/distance invariance.
- **Confidence Gate (`>= 0.80`):** Displays predictions only when predicted probability reaches `CONFIDENCE_THRESHOLD = 0.80`; otherwise displays `"Detecting..."`.
- **Stability Gate (`12` frames):** Confirms a character into the text buffer only after `STABLE_FRAMES = 12` consecutive frames above threshold, with repeat-letter locking until the hand is removed or changed.

## Phase 1 Scope
- Static ASL alphabet letters **`A–Z` excluding `J` and `Z`** (which require motion sequences), plus **`space`** and **`del`**.

## Model Performance
Trained on `5,293` collected landmark samples (`80/20` stratified split: `4,234` train / `1,059` test across `24` classes):

| Model | Test Accuracy |
| --- | --- |
| **SVM (RBF, `probability=True`)** *(Selected)* | **99.06%** |
| MLP Neural Network | 99.06% |
| Random Forest (`n_estimators=200`) | 98.68% |

![Confusion Matrix](confusion_matrix.png)

## Project Structure
```text
sign_translator/
├── config.py             # Thresholds, frame counts, file paths, labels, camera settings
├── utils.py              # Landmark normalization, CSV helpers, OpenCV text overlays
├── collect_data.py       # Interactive webcam tool to record landmark samples to CSV
├── train_model.py        # Evaluates RF, SVM, MLP; saves best model & confusion matrix
├── app.py                # Real-time webcam translator with confidence & stability gates
├── data/
│   └── landmarks.csv     # Normalized 63-feature landmark dataset
├── models/
│   ├── model.pkl         # Best trained classifier (joblib)
│   └── label_encoder.pkl # Class label encoder (joblib)
├── confusion_matrix.png  # Test set confusion matrix heatmap
├── requirements.txt      # Pinned Python dependencies
└── README.md
```

## Installation

> **Recommended Python Version:** **Python 3.10 or 3.11** (required for `mediapipe==0.10.14` wheel & `mp.solutions.hands` compatibility).

```bash
git clone <your-repo-url>
cd sign_translator
python3.11 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

### 1. Run the Live Translator (Using Pretrained Model)
```bash
python app.py
```
- **Keys:** `C` = Clear text buffer | `B` = Backspace | `Q` / `ESC` = Quit.
- Hold a sign steady until the stability bar fills (`12/12` frames at `>= 80%` confidence).
- Remove your hand or change signs before repeating the same letter.

### 2. Collect Custom Landmark Data (Optional)
```bash
python collect_data.py
```
- **Select class:** Press `A–Z` (excluding `J` and `Z`), `1` for `space`, `2` for `del`.
- **Record:** Hold `SPACE` or press `ENTER` (hands-free toggle) to append samples (`300–500` recommended per class). Slightly move, tilt, and vary camera distance/lighting while recording.
- **Quit:** Press `ESC` or `0` (kept separate so `Q` selects the letter `Q`).

### 3. Train & Evaluate the Model
```bash
python train_model.py
```
- Compares `RandomForestClassifier`, `SVC(probability=True)`, and `MLPClassifier` on a stratified 80/20 split.
- Prints the classification report and most confused letter pairs, then saves `models/model.pkl`, `models/label_encoder.pkl`, and `confusion_matrix.png`.

## How It Works (Architecture Overview)
1. **Detection:** OpenCV captures mirrored `640x480` frames and passes RGB images to MediaPipe Hands.
2. **Preprocessing (`utils.py`):** Both training and live inference run the exact same `normalize_landmarks()` function (`wrist -> origin`, `left-hand x-flip`, `max-distance scaling`, `63` features).
3. **Classification & Filtering (`app.py`):** `model.predict_proba()` outputs class probabilities; predictions below `0.80` are suppressed (`"Detecting..."`), and only `12` consecutive matching high-confidence frames append a character.
