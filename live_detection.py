
import cv2
import time
import joblib
import numpy as np

from collections import deque, Counter
from src.hand_tracker import HandTracker


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

MODEL_PATH = "outputs/asl_rf_model.joblib"

CONFIDENCE_THRESHOLD = 0.65
STABLE_FRAMES = 7
STABLE_RATIO = 0.80

# How long a gesture must remain stable before committing
COMMIT_DELAY = 0.7

# How long the hand must disappear before allowing
# the same letter to be entered again
RELEASE_DELAY = 0.45

# ---------------------------------------
# DISPLAY FUNCTION
# ---------------------------------------

def draw_text_panel(frame, recognized_text, current_prediction):

    height, width = frame.shape[:2]

    panel_height = 155

    # Bottom panel
    cv2.rectangle(
        frame,
        (0, height - panel_height),
        (width, height),
        (35, 35, 35),
        -1
    )

    # Heading
    cv2.putText(
        frame,
        "RECOGNIZED LETTERS:",
        (20, height - 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (200, 200, 200),
        2
    )

    # Show accumulated letters
    display_text = recognized_text if recognized_text else "_"

    # Keep the latest text visible
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9
    thickness = 2

    available_width = width - 40

    while (
        cv2.getTextSize(
            display_text,
            font,
            font_scale,
            thickness
        )[0][0] > available_width
        and font_scale > 0.4
    ):
        font_scale -= 0.05

    cv2.putText(
        frame,
        display_text,
        (20, height - 75),
        font,
        font_scale,
        (0, 255, 0),
        thickness
    )

    # Current prediction
    cv2.putText(
        frame,
        f"Current Sign: {current_prediction}",
        (20, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )

    return frame


# ---------------------------------------
# MAIN APPLICATION
# ---------------------------------------

def main():

    print("\nStarting SignVision AI...")

    # Load trained model
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]

    tracker = HandTracker()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():

        print("Unable to access webcam")

        tracker.close()

        return

    # -----------------------------------
    # PERSISTENT TEXT STORAGE
    # -----------------------------------

    recognized_text = ""

    prediction_history = deque(
        maxlen=STABLE_FRAMES
    )

    candidate_label = None

    candidate_since = None

    last_committed_label = None

    no_hand_since = None

    previous_time = time.time()

    print("\nSignVision AI is running!")
    print("--------------------------------")
    print("Q         : Exit")
    print("C         : Clear complete text")
    print("Backspace : Delete last character")
    print("Space     : Insert space")
    print("--------------------------------")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            current_time = time.monotonic()

            # -----------------------------------
            # 1. HAND DETECTION
            # -----------------------------------

            result = tracker.detect(frame)

            frame = tracker.draw_landmarks(
                frame,
                result
            )

            current_prediction = ""
            confidence = 0.0

            # -----------------------------------
            # 2. LANDMARK EXTRACTION
            # -----------------------------------

            if result.hand_landmarks:

                no_hand_since = None

                landmarks = result.hand_landmarks[0]

                features = []

                for landmark in landmarks:

                    features.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                input_data = np.array(
                    features,
                    dtype=np.float32
                ).reshape(1, -1)

                # -----------------------------------
                # 3. MODEL PREDICTION
                # -----------------------------------

                probabilities = model.predict_proba(
                    input_data
                )[0]

                best_index = np.argmax(probabilities)

                predicted_label = model.classes_[best_index]

                confidence = float(
                    probabilities[best_index]
                )

                if confidence >= CONFIDENCE_THRESHOLD:

                    current_prediction = predicted_label

                    prediction_history.append(
                        predicted_label
                    )

                else:

                    prediction_history.clear()

                    candidate_label = None

                # -----------------------------------
                # 4. STABLE PREDICTION
                # -----------------------------------

                if len(prediction_history) == STABLE_FRAMES:

                    counts = Counter(prediction_history)

                    stable_label, occurrences = counts.most_common(1)[0]

                    stability = (
                        occurrences / STABLE_FRAMES
                    )

                    if stability >= STABLE_RATIO:

                        if stable_label != candidate_label:

                            candidate_label = stable_label

                            candidate_since = current_time

                        # -----------------------------------
                        # 5. APPEND LETTER ONLY ONCE
                        # -----------------------------------

                        elif (
                            current_time - candidate_since >= COMMIT_DELAY
                            and stable_label != last_committed_label
                        ):

                            recognized_text += stable_label

                            last_committed_label = stable_label

                            print(
                                "Recognized text:",
                                recognized_text
                            )

                            # Reset candidate timer
                            candidate_since = current_time

                else:

                    candidate_label = None

            else:

                # -----------------------------------
                # 6. HAND REMOVED
                # -----------------------------------

                prediction_history.clear()

                candidate_label = None

                current_prediction = ""

                if no_hand_since is None:

                    no_hand_since = current_time

                # Allow the same letter to be entered again
                if (
                    current_time - no_hand_since
                    >= RELEASE_DELAY
                ):

                    last_committed_label = None

            # -----------------------------------
            # 7. FPS CALCULATION
            # -----------------------------------

            fps = 1 / max(
                time.time() - previous_time,
                0.000001
            )

            previous_time = time.time()

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # -----------------------------------
            # 8. CURRENT PREDICTION DISPLAY
            # -----------------------------------

            if current_prediction:

                status = (
                    f"Prediction: {current_prediction} "
                    f"| Confidence: {confidence * 100:.1f}%"
                )

                color = (0, 255, 0)

            else:

                status = "No confident sign detected"

                color = (0, 165, 255)

            cv2.putText(
                frame,
                status,
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            # -----------------------------------
            # 9. PERSISTENT LETTER DISPLAY
            # -----------------------------------

            frame = draw_text_panel(
                frame,
                recognized_text,
                current_prediction
            )

            cv2.imshow(
                "SignVision AI - ASL Recognition",
                frame
            )

            # -----------------------------------
            # 10. KEYBOARD CONTROLS
            # -----------------------------------

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):

                break

            elif key == ord("c"):

                recognized_text = ""

                last_committed_label = None

                candidate_label = None

                prediction_history.clear()

                print("Text cleared!")

            elif key in (8, 127):

                recognized_text = recognized_text[:-1]

                print("Updated text:", recognized_text)

            elif key == 32:

                recognized_text += " "

                print("Updated text:", recognized_text)

    finally:

        camera.release()

        cv2.destroyAllWindows()

        tracker.close()

        print("\nSignVision AI stopped.")

        print("Final recognized text:", recognized_text)


if __name__ == "__main__":

    main()
