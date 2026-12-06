
import cv2
import time
import joblib
import threading
import numpy as np
import streamlit as st

from collections import deque, Counter
from pathlib import Path
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from streamlit_autorefresh import st_autorefresh

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "outputs" / "asl_rf_model.joblib"

CONFIDENCE_THRESHOLD = 0.65
STABLE_FRAMES = 7
STABLE_RATIO = 0.80
COMMIT_DELAY = 0.7
RELEASE_DELAY = 0.45


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    return bundle["model"]


# --------------------------------------------------
# VIDEO PROCESSOR
# --------------------------------------------------

class SignVisionProcessor(VideoProcessorBase):

    def __init__(self):
        from src.hand_tracker import HandTracker

        self.model = load_model()
        self.tracker = HandTracker()

        self.lock = threading.Lock()

        self.recognized_text = ""

        self.prediction_history = deque(
            maxlen=STABLE_FRAMES
        )

        self.candidate_label = None
        self.candidate_since = None

        self.last_committed_label = None
        self.no_hand_since = None

        self.current_prediction = ""
        self.current_confidence = 0.0
        self.status = "Show your hand"
        self.fps = 0.0

        self.previous_time = time.time()

    def clear_text(self):
        with self.lock:
            self.recognized_text = ""
            self.last_committed_label = None
            self.candidate_label = None
            self.candidate_since = None
            self.prediction_history.clear()

    def delete_last_character(self):
        with self.lock:
            self.recognized_text = self.recognized_text[:-1]

    def add_space(self):
        with self.lock:
            if self.recognized_text and not self.recognized_text.endswith(" "):
                self.recognized_text += " "

    def get_text(self):
        with self.lock:
            return self.recognized_text

    def get_status(self):
        with self.lock:
            return {
                "prediction": self.current_prediction,
                "confidence": self.current_confidence,
                "status": self.status,
                "fps": self.fps,
                "text": self.recognized_text,
            }

    def draw_overlay(self, frame):

        height, width = frame.shape[:2]

        # Bottom panel
        panel_height = 115

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (0, height - panel_height),
            (width, height),
            (20, 20, 20),
            -1
        )

        frame = cv2.addWeighted(
            overlay, 0.85, frame, 0.15, 0
        )

        with self.lock:
            text = self.recognized_text
            prediction = self.current_prediction
            confidence = self.current_confidence

        cv2.putText(
            frame,
            "RECOGNIZED TEXT:",
            (20, height - 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (200, 200, 200),
            2
        )

        display_text = text[-35:] if text else "_"

        cv2.putText(
            frame,
            display_text,
            (20, height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (80, 255, 120),
            2
        )

        cv2.putText(
            frame,
            f"Sign: {prediction or '--'}",
            (width - 210, height - 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.0%}",
            (width - 210, height - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (100, 220, 255),
            2
        )

        return frame

    def recv(self, video_frame):

        frame = video_frame.to_ndarray(format="bgr24")

        now = time.time()

        elapsed = now - self.previous_time

        if elapsed > 0:
            fps = 1 / elapsed
        else:
            fps = 0

        self.previous_time = now

        result = self.tracker.detect(frame)

        frame = self.tracker.draw_landmarks(
            frame, result
        )

        if result.hand_landmarks:

            landmarks = result.hand_landmarks[0]

            features = []

            for landmark in landmarks:
                features.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            input_data = np.asarray(
                features,
                dtype=np.float32
            ).reshape(1, -1)

            probabilities = self.model.predict_proba(
                input_data
            )[0]

            best_index = np.argmax(probabilities)

            predicted_label = str(
                self.model.classes_[best_index]
            )

            confidence = float(
                probabilities[best_index]
            )

            with self.lock:

                self.no_hand_since = None
                self.current_confidence = confidence

                if confidence >= CONFIDENCE_THRESHOLD:

                    self.prediction_history.append(
                        predicted_label
                    )

                    self.current_prediction = predicted_label
                    self.status = "Recognizing sign"

                    if len(self.prediction_history) == STABLE_FRAMES:

                        counts = Counter(
                            self.prediction_history
                        )

                        stable_label, count = counts.most_common(1)[0]

                        stability = count / STABLE_FRAMES

                        if stability >= STABLE_RATIO:

                            if stable_label != self.candidate_label:

                                self.candidate_label = stable_label
                                self.candidate_since = now

                            elif (
                                self.candidate_since is not None
                                and now - self.candidate_since >= COMMIT_DELAY
                                and stable_label != self.last_committed_label
                            ):

                                self.recognized_text += stable_label

                                self.last_committed_label = stable_label

                                self.status = f"Added {stable_label}"

                else:

                    self.prediction_history.clear()
                    self.candidate_label = None
                    self.candidate_since = None

                    self.current_prediction = ""
                    self.status = "Low confidence"

        else:

            with self.lock:

                self.current_prediction = ""
                self.current_confidence = 0.0
                self.status = "No hand detected"

                self.prediction_history.clear()
                self.candidate_label = None
                self.candidate_since = None

                if self.no_hand_since is None:
                    self.no_hand_since = now

                elif now - self.no_hand_since >= RELEASE_DELAY:
                    self.last_committed_label = None

        with self.lock:
            self.fps = fps

        frame = self.draw_overlay(frame)

        return video_frame.from_ndarray(
            frame,
            format="bgr24"
        )

    def stop(self):
        if hasattr(self, "tracker"):
            self.tracker.close()


# --------------------------------------------------
# STREAMLIT INTERFACE
# --------------------------------------------------

st.set_page_config(
    page_title="SignVision AI",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 SignVision AI")
st.caption(
    "Real-time American Sign Language alphabet recognition"
)

st.markdown(
    """
    Show an ASL alphabet sign to your camera.
    Hold it steady until it is recognized and added to your text.
    Briefly remove your hand between repeated letters.
    """
)

try:
    load_model()
except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# --------------------------------------------------
# CAMERA
# --------------------------------------------------

ctx = webrtc_streamer(
    key="signvision-camera",
    video_processor_factory=SignVisionProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True,
)
st_autorefresh(
    interval=500,
    key="signvision_refresh"
)


# --------------------------------------------------
# RECOGNIZED TEXT AND CONTROLS
# --------------------------------------------------

st.divider()

st.subheader("Recognized Text")

processor = ctx.video_processor

if processor is not None:

    status_data = processor.get_status()

    st.markdown(
        f"""
        <div style="
            background-color:#17212b;
            padding:22px;
            border-radius:12px;
            min-height:75px;
            font-size:30px;
            color:#65e6a5;
            letter-spacing:3px;
            word-break:break-word;
        ">
        {status_data["text"] or "Your recognized text will appear here"}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write(
        f"**Current sign:** {status_data['prediction'] or '--'}"
    )

    st.write(
        f"**Confidence:** {status_data['confidence']:.1%}"
    )

    st.write(
        f"**Status:** {status_data['status']}"
    )

    st.write(
        f"**FPS:** {status_data['fps']:.1f}"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("⌫ Backspace", use_container_width=True):
            processor.delete_last_character()
            st.rerun()

    with col2:
        if st.button("Space", use_container_width=True):
            processor.add_space()
            st.rerun()

    with col3:
        if st.button("Clear Text", use_container_width=True):
            processor.clear_text()
            st.rerun()

else:

    st.info(
        "Start the camera above to begin recognizing ASL signs."
    )


# --------------------------------------------------
# INSTRUCTIONS
# --------------------------------------------------

with st.expander("How to use SignVision AI"):

    st.markdown(
        """
        1. Allow browser camera access.
        2. Start the webcam.
        3. Show one ASL alphabet sign clearly.
        4. Hold the sign steady until it is committed.
        5. Remove your hand briefly before showing the next sign.
        6. Use Backspace, Space, or Clear Text to edit the result.

        **Recognition settings**

        - Minimum confidence: 65%
        - Stable frames: 7
        - Required agreement: 80%
        - Commit delay: 0.7 seconds
        - Release delay: 0.45 seconds
        """
    )
