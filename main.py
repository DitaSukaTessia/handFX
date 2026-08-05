import cv2
import mediapipe as mp
import time

from gesture import *
from geometry import *
from renderer import draw_dynamic_rect
from tracker import QuadTracker
from filter_manager import FilterManager

# =====================================
# CONFIG
# =====================================

DEBUG = False
SHOW_FPS = False

FRAME_HOLD = 5

# =====================================
# MediaPipe Setup
# =====================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

draw = mp.solutions.drawing_utils

# =====================================
# Webcam
# =====================================

cap = cv2.VideoCapture(0)

prev_time = 0

tracker = QuadTracker(alpha=0.25)

filter_manager = FilterManager()

# =====================================
# Tracking State
# =====================================

hold_counter = 0
last_rect = None
v_lock = False

# =====================================
# Main Loop
# =====================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    h, w, _ = frame.shape

    # =====================================
    # Hand Detection
    # =====================================

       # =====================================
    # Hand Detection
    # =====================================

    if results.multi_hand_landmarks:

        hands_dict = {}

        for hand, hand_type in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            label = hand_type.classification[0].label
            hands_dict[label] = hand

            if DEBUG:
                draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

                if is_point(hand):
                    gesture = "POINT"
                elif is_v(hand):
                    gesture = "V"
                else:
                    gesture = "OTHER"

                x = int(hand.landmark[0].x * w)
                y = int(hand.landmark[0].y * h)

                cv2.putText(
                    frame,
                    f"{label} : {gesture}",
                    (x, y - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2
                )

        left = hands_dict.get("Left")
        right = hands_dict.get("Right")

        if left is not None and right is not None:

            # =====================================
            # Switch Filter
            # =====================================

            switch_filter = (
                (is_point(left) and is_v(right)) or
                (is_point(right) and is_v(left))
            )

            if switch_filter:

                if not v_lock:
                    filter_manager.next()
                    v_lock = True

            else:
                v_lock = False

            # =====================================
            # Dynamic Quad
            # =====================================

            if is_point(left) and is_point(right):

                rect = build_dynamic_rect(
                    left,
                    right,
                    w,
                    h
                )

                rect = tracker.update(rect)

                last_rect = rect.copy()

                hold_counter = FRAME_HOLD

            else:

                hold_counter = max(
                    hold_counter - 1,
                    0
                )

        else:

            hold_counter = max(
                hold_counter - 1,
                0
            )

    else:

        hold_counter = max(
            hold_counter - 1,
            0
        )

    # =====================================
    # Render Quad
    # =====================================

    if hold_counter > 0 and last_rect is not None:

        frame = filter_manager.apply(
            frame,
            last_rect
        )

        frame = draw_dynamic_rect(
            frame,
            last_rect
        )

    # =====================================
    # Debug
    # =====================================

    if DEBUG:

        cv2.putText(
            frame,
            f"Filter : {filter_manager.current_name()}",
            (20,35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,255),
            2
        )
    # =====================================
    # FPS
    # =====================================

    current = time.time()

    fps = 1 / (current - prev_time) if prev_time else 0

    prev_time = current

    if SHOW_FPS:

        cv2.putText(
            frame,
            f"FPS : {int(fps)}",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

    # =====================================
    # Window
    # =====================================

    cv2.imshow("HandFX", frame)

    if cv2.waitKey(1) == 27:
        break

# =====================================
# Cleanup
# =====================================

cap.release()
cv2.destroyAllWindows()