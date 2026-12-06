
import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


class HandTracker:

    def __init__(self, model_path="models/hand_landmarker.task"):

        self.mp_image = mp.Image
        self.mp_image_format = mp.ImageFormat

        self.connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=model_path
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.HandLandmarker.create_from_options(
            options
        )

        self.start_time = time.time()

    def detect(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_frame = self.mp_image(
            image_format=self.mp_image_format.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            (time.time() - self.start_time) * 1000
        )

        result = self.detector.detect_for_video(
            mp_frame,
            timestamp_ms
        )

        return result

    def draw_landmarks(self, frame, result):

        height, width, _ = frame.shape

        for hand in result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                points.append((x, y))

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

            for connection in self.connections:

                start_idx = connection.start
                end_idx = connection.end

                cv2.line(
                    frame,
                    points[start_idx],
                    points[end_idx],
                    (255, 0, 0),
                    2
                )

        return frame

    def close(self):
        self.detector.close()
