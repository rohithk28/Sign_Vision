
import cv2
import csv
import os
import time
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "models/hand_landmarker.task"
CSV_PATH = "dataset/hand_gestures.csv"

os.makedirs("dataset", exist_ok=True)


def extract_features(landmarks):

    points = np.array([
        [lm.x, lm.y, lm.z]
        for lm in landmarks
    ], dtype=np.float32)

    # Wrist-relative coordinates
    points -= points[0]

    # Normalize using middle finger MCP
    scale = np.linalg.norm(points[9])

    if scale < 1e-6:
        return None

    points /= scale

    return points.flatten()


def main():

    gesture = input("Enter gesture name: ").strip().upper()

    if not gesture:
        raise ValueError("Gesture name cannot be empty")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=MODEL_PATH
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1
    )

    os.makedirs("dataset", exist_ok=True)

    file_exists = os.path.exists(CSV_PATH)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    saved = 0
    frame_id = 0

    try:

        with vision.HandLandmarker.create_from_options(
            options
        ) as landmarker:

            with open(
                CSV_PATH,
                "a",
                newline="",
                buffering=1024 * 64
            ) as file:

                writer = csv.writer(file)

                if not file_exists or os.path.getsize(CSV_PATH) == 0:

                    writer.writerow(
                        ["label"] +
                        [f"f{i}" for i in range(63)]
                    )

                print("\nPress S to save a sample")
                print("Press Q to quit")

                while True:

                    success, frame = cap.read()

                    if not success:
                        break

                    frame = cv2.flip(frame, 1)

                    rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    frame_id += 1

                    timestamp_ms = frame_id * 33

                    result = landmarker.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )

                    features = None

                    if result.hand_landmarks:

                        landmarks = result.hand_landmarks[0]

                        features = extract_features(landmarks)

                        for lm in landmarks:

                            x = int(lm.x * frame.shape[1])
                            y = int(lm.y * frame.shape[0])

                            cv2.circle(
                                frame,
                                (x, y),
                                5,
                                (0, 255, 0),
                                -1
                            )

                    status = (
                        "HAND DETECTED"
                        if features is not None
                        else "SHOW YOUR HAND"
                    )

                    cv2.putText(
                        frame,
                        f"Gesture: {gesture}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Samples: {saved}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        status,
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2
                    )

                    cv2.imshow(
                        "SignVision Dataset Collector",
                        frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("s"):

                        if features is not None:

                            writer.writerow(
                                [gesture] + features.tolist()
                            )

                            saved += 1

                            # Flush every 10 samples, not every sample
                            if saved % 10 == 0:
                                file.flush()

                            print(f"Saved {gesture}: {saved}")

                        else:
                            print("No hand detected!")

                    elif key == ord("q"):
                        break

                file.flush()

    finally:

        cap.release()
        cv2.destroyAllWindows()

    print(f"\nCollection completed: {saved} samples")


if __name__ == "__main__":
    main()
