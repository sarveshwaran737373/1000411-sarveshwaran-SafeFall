# ============================================================
# SafeFall AI - Model Training Pipeline
# ============================================================

print("=" * 70)
print("SafeFall AI - TRAIN MODEL")
print("=" * 70)

import os
import glob
import re
import math
import shutil
import urllib.request
import subprocess
import tempfile

import cv2
import joblib
import numpy as np
import pandas as pd

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_SLUG = "tuyenldvn/falldataset-imvia"

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "model"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "safe_fall_model.pkl"
)

FEATURE_CSV = os.path.join(
    PROJECT_ROOT,
    "training_features.csv"
)

POSE_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "pose_landmarker_full.task"
)

POSE_MODEL_URL = (
    "https://storage.googleapis.com/"
    "mediapipe-models/"
    "pose_landmarker/"
    "pose_landmarker_full/"
    "float16/1/"
    "pose_landmarker_full.task"
)


TRAINING_FOLDERS = [
    "Coffee_room_01",
    "Coffee_room_02",
    "Home_01",
    "Home_02"
]


# ============================================================
# DATASET DOWNLOAD
# ============================================================

def download_dataset():

    print()
    print("=" * 70)
    print("[1/7] DOWNLOADING KAGGLE DATASET")
    print("=" * 70)

    try:

        import kagglehub

    except ImportError:

        raise RuntimeError(
            "\nKaggleHub is not installed.\n"
            "Install it with:\n"
            "pip install kagglehub"
        )

    print()
    print("Dataset:")
    print(DATASET_SLUG)

    print()
    print("Kaggle credentials are read from your environment.")
    print("The API key is NOT stored in this project.")

    try:

        dataset_path = kagglehub.dataset_download(
            DATASET_SLUG
        )

    except Exception as e:

        raise RuntimeError(
            "\nCould not download the Kaggle dataset.\n\n"
            "Make sure your Kaggle API credentials are configured "
            "in your environment.\n\n"
            f"Original error:\n{e}"
        )

    print()
    print("[OK] Dataset downloaded.")
    print("Location:")
    print(dataset_path)

    return dataset_path


# ============================================================
# FIND DATASET ROOT
# ============================================================

def find_dataset_root(download_path):

    print()
    print("=" * 70)
    print("[2/7] LOCATING DATASET")
    print("=" * 70)

    # First check whether the expected folders are directly here.

    direct_matches = 0

    for folder in TRAINING_FOLDERS:

        if os.path.isdir(
            os.path.join(
                download_path,
                folder
            )
        ):

            direct_matches += 1

    if direct_matches > 0:

        print(
            "[OK] Dataset root found:",
            download_path
        )

        return download_path

    # Otherwise search recursively.

    for root, dirs, files in os.walk(download_path):

        matches = 0

        for folder in TRAINING_FOLDERS:

            if folder in dirs:

                matches += 1

        if matches >= 2:

            print(
                "[OK] Dataset root found:",
                root
            )

            return root

    raise FileNotFoundError(
        "\nCould not locate the Le2i dataset folders.\n"
        "Expected folders:\n"
        + "\n".join(
            "  - " + folder
            for folder in TRAINING_FOLDERS
        )
    )


# ============================================================
# DOWNLOAD MEDIAPIPE MODEL
# ============================================================

def prepare_pose_model():

    print()
    print("=" * 70)
    print("[3/7] PREPARING MEDIAPIPE POSE MODEL")
    print("=" * 70)

    if os.path.exists(POSE_MODEL_PATH):

        print(
            "[OK] Pose Landmarker already exists."
        )

        return

    print(
        "[*] Downloading Pose Landmarker..."
    )

    try:

        urllib.request.urlretrieve(
            POSE_MODEL_URL,
            POSE_MODEL_PATH
        )

    except Exception as e:

        raise RuntimeError(
            "\nCould not download MediaPipe Pose Landmarker.\n"
            f"Error: {e}"
        )

    print(
        "[OK] Pose Landmarker downloaded."
    )


# ============================================================
# INITIALIZE MEDIAPIPE
# ============================================================

def create_pose_detector():

    try:

        base_options = python.BaseOptions(
            model_asset_path=POSE_MODEL_PATH
        )

        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        detector = (
            vision.PoseLandmarker
            .create_from_options(options)
        )

        print(
            "[OK] MediaPipe Pose Landmarker initialized."
        )

        return detector

    except Exception as e:

        raise RuntimeError(
            "\nCould not initialize MediaPipe.\n"
            f"Error: {e}"
        )


# ============================================================
# ANNOTATION SEARCH
# ============================================================

def find_annotation(video_path, dataset_root):

    video_name = os.path.splitext(
        os.path.basename(video_path)
    )[0]

    search_root = os.path.dirname(
        video_path
    )

    # Search near the video first.

    candidates = glob.glob(
        os.path.join(
            search_root,
            "**",
            video_name + ".txt"
        ),
        recursive=True
    )

    if candidates:

        return sorted(candidates)[0]

    # Search entire dataset.

    candidates = glob.glob(
        os.path.join(
            dataset_root,
            "**",
            video_name + ".txt"
        ),
        recursive=True
    )

    if candidates:

        return sorted(candidates)[0]

    return None


# ============================================================
# READ ANNOTATION
# ============================================================

def read_annotation(annotation_path):

    try:

        with open(
            annotation_path,
            "r",
            errors="ignore"
        ) as file:

            lines = [
                line.strip()
                for line in file
                if line.strip()
            ]

    except Exception:

        return None, None

    numbers = []

    for index, line in enumerate(lines):

        if re.fullmatch(
            r"\d+",
            line
        ):

            numbers.append(
                (
                    index,
                    int(line)
                )
            )

    if len(numbers) < 2:

        return None, None

    # Normal Le2i annotation.

    if numbers[0][0] == 0:

        return (
            numbers[0][1],
            numbers[1][1]
        )

    # Fallback.

    return (
        numbers[-2][1],
        numbers[-1][1]
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def calculate_features(landmarks, previous_landmarks=None):

    if landmarks is None:
        return None

    if len(landmarks) < 25:
        return None

    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_HIP = 23
    RIGHT_HIP = 24

    ls = landmarks[LEFT_SHOULDER]
    rs = landmarks[RIGHT_SHOULDER]
    lh = landmarks[LEFT_HIP]
    rh = landmarks[RIGHT_HIP]

    visibility = [
        getattr(ls, "visibility", 1.0),
        getattr(rs, "visibility", 1.0),
        getattr(lh, "visibility", 1.0),
        getattr(rh, "visibility", 1.0)
    ]

    if min(visibility) < 0.3:
        return None

    # --------------------------------------------------------
    # Shoulder center
    # --------------------------------------------------------

    shoulder_x = (
        ls.x + rs.x
    ) / 2.0

    shoulder_y = (
        ls.y + rs.y
    ) / 2.0

    # --------------------------------------------------------
    # Hip center
    # --------------------------------------------------------

    hip_x = (
        lh.x + rh.x
    ) / 2.0

    hip_y = (
        lh.y + rh.y
    ) / 2.0

    # --------------------------------------------------------
    # Bounding box
    # --------------------------------------------------------

    visible_points = []

    for landmark in landmarks:

        if getattr(
            landmark,
            "visibility",
            1.0
        ) > 0.3:

            visible_points.append(
                landmark
            )

    if len(visible_points) < 4:
        return None

    x_values = [
        landmark.x
        for landmark in visible_points
    ]

    y_values = [
        landmark.y
        for landmark in visible_points
    ]

    min_x = min(x_values)
    max_x = max(x_values)

    min_y = min(y_values)
    max_y = max(y_values)

    bbox_w = max(
        0.01,
        max_x - min_x
    )

    bbox_h = max(
        0.01,
        max_y - min_y
    )

    # --------------------------------------------------------
    # Feature 1: Aspect ratio
    # --------------------------------------------------------

    aspect_ratio = (
        bbox_w / bbox_h
    )

    # --------------------------------------------------------
    # Shoulder -> Hip vector
    # --------------------------------------------------------

    dx = (
        shoulder_x - hip_x
    )

    dy = (
        shoulder_y - hip_y
    )

    # --------------------------------------------------------
    # Feature 2: Torso tilt
    # --------------------------------------------------------

    if abs(dx) < 1e-6:

        tilt_angle = 90.0

    else:

        tilt_angle = math.degrees(
            math.atan2(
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
    # Feature 3: Hip Y
    # --------------------------------------------------------

    hip_y_norm = float(
        np.clip(
            hip_y,
            0.0,
            1.0
        )
    )

    # --------------------------------------------------------
    # Feature 4: Torso ratio
    # --------------------------------------------------------

    torso_length = math.sqrt(
        dx ** 2 +
        dy ** 2
    )

    torso_ratio = (
        torso_length /
        bbox_h
    )

    # --------------------------------------------------------
    # Temporal features
    # --------------------------------------------------------

    v_hip_y = 0.0
    v_tilt = 0.0

    if previous_landmarks is not None:

        if len(previous_landmarks) >= 25:

            prev_ls = previous_landmarks[11]
            prev_rs = previous_landmarks[12]
            prev_lh = previous_landmarks[23]
            prev_rh = previous_landmarks[24]

            prev_hip_y = (
                prev_lh.y +
                prev_rh.y
            ) / 2.0

            # Feature 7:
            # Hip vertical velocity

            v_hip_y = (
                hip_y_norm -
                prev_hip_y
            )

            prev_shoulder_x = (
                prev_ls.x +
                prev_rs.x
            ) / 2.0

            prev_shoulder_y = (
                prev_ls.y +
                prev_rs.y
            ) / 2.0

            prev_hip_x = (
                prev_lh.x +
                prev_rh.x
            ) / 2.0

            prev_hip_y_center = (
                prev_lh.y +
                prev_rh.y
            ) / 2.0

            prev_dx = (
                prev_shoulder_x -
                prev_hip_x
            )

            prev_dy = (
                prev_shoulder_y -
                prev_hip_y_center
            )

            if abs(prev_dx) < 1e-6:

                prev_tilt = 90.0

            else:

                prev_tilt = math.degrees(
                    math.atan2(
                        abs(prev_dy),
                        abs(prev_dx)
                    )
                )

            prev_tilt = float(
                np.clip(
                    prev_tilt,
                    0.0,
                    90.0
                )
            )

            # Feature 8:
            # Torso tilt velocity

            v_tilt = (
                tilt_angle -
                prev_tilt
            )

    return {
        "aspect_ratio": float(
            aspect_ratio
        ),

        "tilt_angle": float(
            tilt_angle
        ),

        "hip_y": float(
            hip_y_norm
        ),

        "torso_ratio": float(
            torso_ratio
        ),

        "bbox_w": float(
            bbox_w
        ),

        "bbox_h": float(
            bbox_h
        ),

        "v_hip_y": float(
            v_hip_y
        ),

        "v_tilt": float(
            v_tilt
        )
    }


# ============================================================
# PROCESS ONE VIDEO
# ============================================================

def process_video(
    video_path,
    annotation_path,
    detector
):

    fall_start, fall_end = read_annotation(
        annotation_path
    )

    if fall_start is None:

        return []

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        print(
            "[WARNING] Could not open:",
            video_path
        )

        return []

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    if fps <= 0:
        fps = 30.0

    features = []

    previous_landmarks = None

    frame_number = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            ((frame_number - 1) / fps)
            * 1000
        )

        try:

            result = detector.detect_for_video(
                mp_image,
                timestamp_ms
            )

        except Exception:

            previous_landmarks = None

            continue

        if (
            result.pose_landmarks is None
            or
            len(result.pose_landmarks) == 0
        ):

            previous_landmarks = None

            continue

        landmarks = result.pose_landmarks[0]

        pose_features = calculate_features(
            landmarks,
            previous_landmarks
        )

        if pose_features is None:

            previous_landmarks = landmarks

            continue

        # ----------------------------------------------------
        # Label frame
        # ----------------------------------------------------

        if fall_start == 0 and fall_end == 0:

            label = 0

        elif (
            frame_number >= fall_start
            and
            frame_number <= fall_end
        ):

            label = 1

        else:

            label = 0

        pose_features["label"] = label

        pose_features["video"] = os.path.basename(
            video_path
        )

        pose_features["video_path"] = os.path.relpath(
            video_path
        )

        features.append(
            pose_features
        )

        previous_landmarks = landmarks

    cap.release()

    return features


# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. Download dataset
    # --------------------------------------------------------

    downloaded_path = download_dataset()

    dataset_root = find_dataset_root(
        downloaded_path
    )

    # --------------------------------------------------------
    # 2. Prepare MediaPipe
    # --------------------------------------------------------

    prepare_pose_model()

    detector = create_pose_detector()

    # --------------------------------------------------------
    # 3. Find videos
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("[4/7] FINDING TRAINING VIDEOS")
    print("=" * 70)

    videos = []

    for folder in TRAINING_FOLDERS:

        folder_path = os.path.join(
            dataset_root,
            folder
        )

        if not os.path.isdir(folder_path):

            print(
                "[WARNING] Missing:",
                folder
            )

            continue

        found = glob.glob(
            os.path.join(
                folder_path,
                "**",
                "*.avi"
            ),
            recursive=True
        )

        videos.extend(found)

    videos = sorted(
        videos
    )

    print()
    print(
        "[OK] Videos found:",
        len(videos)
    )

    if len(videos) == 0:

        detector.close()

        raise RuntimeError(
            "No AVI videos found."
        )

    # --------------------------------------------------------
    # 4. Extract features
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("[5/7] EXTRACTING POSE FEATURES")
    print("=" * 70)

    all_rows = []

    successful_videos = 0
    failed_videos = 0

    for index, video_path in enumerate(
        videos,
        1
    ):

        print()
        print(
            f"[{index}/{len(videos)}]",
            os.path.basename(video_path)
        )

        annotation_path = find_annotation(
            video_path,
            dataset_root
        )

        if annotation_path is None:

            print(
                "  -> Annotation not found"
            )

            failed_videos += 1

            continue

        rows = process_video(
            video_path,
            annotation_path,
            detector
        )

        if len(rows) == 0:

            print(
                "  -> No pose features"
            )

            failed_videos += 1

            continue

        all_rows.extend(
            rows
        )

        successful_videos += 1

        fall_count = sum(
            row["label"] == 1
            for row in rows
        )

        normal_count = sum(
            row["label"] == 0
            for row in rows
        )

        print(
            "  -> Pose frames:",
            len(rows)
        )

        print(
            "  -> FALL:",
            fall_count
        )

        print(
            "  -> NOT_FALL:",
            normal_count
        )

    detector.close()

    # --------------------------------------------------------
    # 5. Create training dataframe
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("[6/7] PREPARING MACHINE LEARNING DATA")
    print("=" * 70)

    if len(all_rows) == 0:

        raise RuntimeError(
            "No training features were extracted."
        )

    df = pd.DataFrame(
        all_rows
    )

    feature_columns = [
        "aspect_ratio",
        "tilt_angle",
        "hip_y",
        "torso_ratio",
        "bbox_w",
        "bbox_h",
        "v_hip_y",
        "v_tilt"
    ]

    X = df[
        feature_columns
    ].astype(float)

    y = df[
        "label"
    ].astype(int)

    groups = df[
        "video"
    ]

    print()
    print(
        "Total feature rows:",
        len(df)
    )

    print(
        "NOT_FALL rows:",
        int(
            (y == 0).sum()
        )
    )

    print(
        "FALL rows:",
        int(
            (y == 1).sum()
        )
    )

    # --------------------------------------------------------
    # Save feature CSV
    # --------------------------------------------------------

    df.to_csv(
        FEATURE_CSV,
        index=False
    )

    print()
    print(
        "[OK] Training features saved:"
    )

    print(
        FEATURE_CSV
    )

    # --------------------------------------------------------
    # Train/test split by VIDEO
    # --------------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y,
            groups
        )
    )

    X_train = X.iloc[
        train_indices
    ]

    X_test = X.iloc[
        test_indices
    ]

    y_train = y.iloc[
        train_indices
    ]

    y_test = y.iloc[
        test_indices
    ]

    print()
    print(
        "Training rows:",
        len(X_train)
    )

    print(
        "Testing rows:",
        len(X_test)
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    print()
    print(
        "[*] Training Random Forest..."
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=18,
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

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print()
    print(
        "=" * 70
    )

    print(
        "MODEL ACCURACY:",
        f"{accuracy * 100:.2f}%"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "Classification report:"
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

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    print()
    print(
        "[*] Saving trained model..."
    )

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    model_package = {

        "model": model,

        "feature_columns":
            feature_columns,

        "labels": {
            0: "NOT_FALL",
            1: "FALL"
        },

        "accuracy":
            float(accuracy),

        "mediapipe_features": [
            "aspect_ratio",
            "tilt_angle",
            "hip_y",
            "torso_ratio",
            "bbox_w",
            "bbox_h",
            "v_hip_y",
            "v_tilt"
        ]
    }

    joblib.dump(
        model_package,
        MODEL_PATH
    )

    print()
    print(
        "=" * 70
    )

    print(
        "SAFEFALL AI MODEL TRAINING COMPLETE"
    )

    print(
        "=" * 70
    )

    print()
    print(
        "Successful videos:",
        successful_videos
    )

    print(
        "Failed videos:",
        failed_videos
    )

    print(
        "Training rows:",
        len(X_train)
    )

    print(
        "Testing rows:",
        len(X_test)
    )

    print(
        "Accuracy:",
        f"{accuracy * 100:.2f}%"
    )

    print()
    print(
        "MODEL:"
    )

    print(
        MODEL_PATH
    )

    print()
    print(
        "The trained model is ready for Streamlit."
    )

    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()
