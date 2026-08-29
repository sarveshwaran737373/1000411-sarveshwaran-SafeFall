import os
import sys
import subprocess
import urllib.request
import warnings

warnings.filterwarnings("ignore")

print("=" * 70)
print("SafeFall AI - Model Training")
print("=" * 70)


# ============================================================
# 1. CHECK REQUIRED PACKAGES
# ============================================================

print("\n[1/7] Checking required packages...")

required_packages = {
    "cv2": "opencv-python-headless",
    "numpy": "numpy",
    "pandas": "pandas",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "mediapipe": "mediapipe"
}

missing = []

for module, package in required_packages.items():

    try:
        __import__(module)
        print(f"[OK] {package}")

    except ImportError:
        print(f"[!] Missing: {package}")
        missing.append(package)


if missing:

    print("\n[*] Installing missing packages...")

    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q"
    ] + missing)

    print("[OK] Missing packages installed.")


# ============================================================
# IMPORTS
# ============================================================

import cv2
import numpy as np
import pandas as pd
import joblib
import mediapipe as mp

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# MediaPipe Tasks API
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


print("\n[OK] All required packages are available.")
print("[OK] MediaPipe version:", mp.__version__)


# ============================================================
# 2. DATASET CONFIGURATION
# ============================================================

print("\n[2/7] Checking training dataset...")

DATASET_PATH = "/content/fall_detection_dataset"

FALL_PATH = os.path.join(
    DATASET_PATH,
    "FALL"
)

NOT_FALL_PATH = os.path.join(
    DATASET_PATH,
    "NOT_FALL"
)

MODEL_DIRECTORY = "/content/model"

MODEL_OUTPUT = os.path.join(
    MODEL_DIRECTORY,
    "safe_fall_model.pkl"
)


if not os.path.exists(DATASET_PATH):

    raise FileNotFoundError(
        "\nSafeFall training dataset was not found:\n"
        f"{DATASET_PATH}\n\n"
        "Run Code 2 first."
    )


if not os.path.exists(FALL_PATH):

    raise FileNotFoundError(
        "\nFALL folder was not found:\n"
        f"{FALL_PATH}\n\n"
        "Run Code 2 first."
    )


if not os.path.exists(NOT_FALL_PATH):

    raise FileNotFoundError(
        "\nNOT_FALL folder was not found:\n"
        f"{NOT_FALL_PATH}\n\n"
        "Run Code 2 first."
    )


os.makedirs(
    MODEL_DIRECTORY,
    exist_ok=True
)


fall_images = []
not_fall_images = []


for root, dirs, files in os.walk(FALL_PATH):

    for file in files:

        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        ):

            fall_images.append(
                os.path.join(root, file)
            )


for root, dirs, files in os.walk(NOT_FALL_PATH):

    for file in files:

        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        ):

            not_fall_images.append(
                os.path.join(root, file)
            )


print("[OK] FALL images:", len(fall_images))
print("[OK] NOT_FALL images:", len(not_fall_images))


if len(fall_images) == 0:

    raise RuntimeError(
        "No FALL images were found."
    )


if len(not_fall_images) == 0:

    raise RuntimeError(
        "No NOT_FALL images were found."
    )


# ============================================================
# 3. DOWNLOAD POSE LANDMARKER MODEL
# ============================================================

print("\n[3/7] Preparing MediaPipe Pose Landmarker...")

POSE_MODEL_PATH = "/content/pose_landmarker_full.task"

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/"
    "float16/1/"
    "pose_landmarker_full.task"
)


if not os.path.exists(POSE_MODEL_PATH):

    print("[*] Pose model not found.")
    print("[*] Downloading Pose Landmarker model...")

    try:

        urllib.request.urlretrieve(
            POSE_MODEL_URL,
            POSE_MODEL_PATH
        )

        print(
            "[OK] Pose Landmarker model downloaded."
        )

    except Exception as e:

        raise RuntimeError(
            "\nCould not download the Pose Landmarker model.\n"
            f"Error: {e}"
        )

else:

    print(
        "[OK] Pose Landmarker model already exists."
    )


# ============================================================
# CREATE MEDIAPIPE LANDMARKER
# ============================================================

base_options = python.BaseOptions(
    model_asset_path=POSE_MODEL_PATH
)

options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

pose_landmarker = vision.PoseLandmarker.create_from_options(
    options
)

print(
    "[OK] MediaPipe Pose Landmarker initialized."
)


# ============================================================
# 4. FEATURE EXTRACTION
# ============================================================

print("\n[4/7] Extracting pose features...")


def calculate_features(landmarks):
    """
    Extracts 8 pose/biomechanical features.
    """

    if landmarks is None:
        return None

    if len(landmarks) < 25:
        return None


    # --------------------------------------------------------
    # MediaPipe landmark indices
    # --------------------------------------------------------

    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]

    left_hip = landmarks[23]
    right_hip = landmarks[24]


    # --------------------------------------------------------
    # Shoulder center
    # --------------------------------------------------------

    shoulder_x = (
        left_shoulder.x +
        right_shoulder.x
    ) / 2.0

    shoulder_y = (
        left_shoulder.y +
        right_shoulder.y
    ) / 2.0


    # --------------------------------------------------------
    # Hip center
    # --------------------------------------------------------

    hip_x = (
        left_hip.x +
        right_hip.x
    ) / 2.0

    hip_y = (
        left_hip.y +
        right_hip.y
    ) / 2.0


    # --------------------------------------------------------
    # Visible landmarks
    # --------------------------------------------------------

    visible = []

    for landmark in landmarks:

        visibility = getattr(
            landmark,
            "visibility",
            1.0
        )

        if visibility > 0.3:

            visible.append(
                landmark
            )


    if len(visible) < 4:

        return None


    x_values = [
        landmark.x
        for landmark in visible
    ]

    y_values = [
        landmark.y
        for landmark in visible
    ]


    min_x = min(x_values)
    max_x = max(x_values)

    min_y = min(y_values)
    max_y = max(y_values)


    # --------------------------------------------------------
    # Bounding box
    # --------------------------------------------------------

    bbox_w = max(
        0.01,
        max_x - min_x
    )

    bbox_h = max(
        0.01,
        max_y - min_y
    )


    # --------------------------------------------------------
    # Feature 1
    # Aspect ratio
    # --------------------------------------------------------

    aspect_ratio = (
        bbox_w /
        bbox_h
    )


    # --------------------------------------------------------
    # Torso vector
    # --------------------------------------------------------

    dx = (
        shoulder_x -
        hip_x
    )

    dy = (
        shoulder_y -
        hip_y
    )


    # --------------------------------------------------------
    # Feature 2
    # Torso tilt
    # --------------------------------------------------------

    if abs(dx) < 1e-6:

        tilt_angle = 90.0

    else:

        tilt_angle = np.degrees(
            np.arctan2(
                abs(dy),
                abs(dx)
            )
        )


    tilt_angle = float(
        np.clip(
            tilt_angle,
            0.0,
            90.0
        )
    )


    # --------------------------------------------------------
    # Feature 3
    # Hip vertical position
    # --------------------------------------------------------

    hip_y_norm = float(
        np.clip(
            hip_y,
            0.0,
            1.0
        )
    )


    # --------------------------------------------------------
    # Feature 4
    # Torso ratio
    # --------------------------------------------------------

    torso_length = np.sqrt(
        dx ** 2 +
        dy ** 2
    )

    torso_ratio = (
        torso_length /
        bbox_h
    )


    # --------------------------------------------------------
    # Features 5 and 6
    # Bounding box
    # --------------------------------------------------------

    return [
        float(aspect_ratio),
        float(tilt_angle),
        float(hip_y_norm),
        float(torso_ratio),
        float(bbox_w),
        float(bbox_h),
        float(dx),
        float(dy)
    ]


# ============================================================
# IMAGE PROCESSING
# ============================================================

def process_image(image_path):

    image = cv2.imread(
        image_path
    )

    if image is None:

        return None


    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    try:

        result = pose_landmarker.detect(
            mp_image
        )

    except Exception:

        return None


    if not result.pose_landmarks:

        return None


    landmarks = result.pose_landmarks[0]


    return calculate_features(
        landmarks
    )


# ============================================================
# EXTRACT DATASET
# ============================================================

features = []
labels = []


total_images = (
    len(fall_images) +
    len(not_fall_images)
)

processed = 0
detected = 0


all_images = []


for path in fall_images:

    all_images.append(
        (path, 1)
    )


for path in not_fall_images:

    all_images.append(
        (path, 0)
    )


for image_path, label in all_images:

    processed += 1

    if processed % 500 == 0:

        print(
            f"Processed {processed}/{total_images} "
            f"| poses detected: {detected}"
        )


    pose_features = process_image(
        image_path
    )


    if pose_features is None:

        continue


    features.append(
        pose_features
    )

    labels.append(
        label
    )

    detected += 1


print()
print(
    "[OK] Images processed:",
    processed
)

print(
    "[OK] Valid pose samples:",
    detected
)


if len(features) < 20:

    raise RuntimeError(
        "\nToo few valid pose samples were detected.\n"
        "MediaPipe may not be detecting people in the images."
    )


# ============================================================
# CREATE DATAFRAME
# ============================================================

feature_names = [
    "aspect_ratio",
    "tilt_angle",
    "hip_y",
    "torso_ratio",
    "bbox_w",
    "bbox_h",
    "torso_dx",
    "torso_dy"
]


X = pd.DataFrame(
    features,
    columns=feature_names
)

y = np.array(
    labels
)


print()
print(
    "[OK] Feature matrix:",
    X.shape
)

print(
    "[OK] FALL samples:",
    int(np.sum(y == 1))
)

print(
    "[OK] NOT_FALL samples:",
    int(np.sum(y == 0))
)


# ============================================================
# 5. TRAIN / TEST SPLIT
# ============================================================

print("\n[5/7] Splitting dataset...")


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print(
    "[OK] Training samples:",
    len(X_train)
)

print(
    "[OK] Testing samples:",
    len(X_test)
)


# ============================================================
# 6. TRAIN RANDOM FOREST
# ============================================================

print("\n[6/7] Training Random Forest classifier...")


model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_split=4,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)


model.fit(
    X_train,
    y_train
)


print(
    "[OK] Model training completed."
)


# ============================================================
# EVALUATION
# ============================================================

predictions = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    predictions
)


print()
print("=" * 70)
print("MODEL EVALUATION")
print("=" * 70)


print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


print(
    "\nClassification Report:"
)


print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "NOT_FALL",
            "FALL"
        ],
        zero_division=0
    )
)


print(
    "Confusion Matrix:"
)


print(
    confusion_matrix(
        y_test,
        predictions
    )
)


# ============================================================
# 7. SAVE MODEL
# ============================================================

print("\n[7/7] Saving trained model...")


model_package = {
    "model": model,
    "features": feature_names,
    "labels": {
        0: "NOT_FALL",
        1: "FALL"
    },
    "accuracy": float(accuracy)
}


joblib.dump(
    model_package,
    MODEL_OUTPUT
)


print(
    "[OK] Model saved successfully."
)


print()
print(
    "Model file:"
)

print(
    MODEL_OUTPUT
)


# ============================================================
# CLEANUP
# ============================================================

pose_landmarker.close()


print()
print("=" * 70)
print("SafeFall AI - MODEL TRAINING COMPLETE")
print("=" * 70)

print()
print("The trained model is ready.")

print()
print("Next step:")
print("Upload the REAL safe_fall_model.pkl")
print("to the GitHub model/ folder.")

print("=" * 70)
