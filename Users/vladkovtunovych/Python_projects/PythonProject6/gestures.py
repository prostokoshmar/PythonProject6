import cv2
import mediapipe as mp

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# For custom colors and thickness
draw_style = mp.solutions.drawing_styles

# Finger tip landmarks (for counting)
FINGER_TIPS = [4, 8, 12, 16, 20]

# Initialize webcam
cap = cv2.VideoCapture(0-0)  # 0 is usually the built-in front camera on MacBook

# Hand tracking
with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
) as hands:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
                # Draw skeleton
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    draw_style.get_default_hand_landmarks_style(),
                    draw_style.get_default_hand_connections_style()
                )

                # Determine handedness
                label = handedness.classification[0].label  # 'Left' or 'Right'

                # Gesture detection
                landmarks = hand_landmarks.landmark
                fingers = []

                # Thumb
                if label == "Right":
                    fingers.append(1 if landmarks[4].x < landmarks[3].x else 0)
                else:
                    fingers.append(1 if landmarks[4].x > landmarks[3].x else 0)

                # Other fingers
                for tip in FINGER_TIPS[1:]:
                    fingers.append(1 if landmarks[tip].y < landmarks[tip - 2].y else 0)

                total = sum(fingers)

                # Classify gesture
                gesture = "Unknown"
                if total == 0:
                    gesture = "Fist"
                elif total == 5:
                    gesture = "Open Hand"
                elif total == 2 and fingers[1] == 1 and fingers[2] == 1:
                    gesture = "Peace️"
                elif total == 1 and fingers[2] == 1:
                    gesture = "Fuck"
                elif total == 1 and fingers[0] == 1:
                    gesture = "Thumbs Up"

                # Draw label
                h, w, _ = frame.shape
                cx = int(landmarks[9].x * w)
                cy = int(landmarks[9].y * h)

                cv2.putText(frame, f"{label} - {gesture}", (cx - 50, cy - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Multi-Hand Gesture Recognition", frame)
        if cv2.waitKey(5) & 0xFF == 27:  # ESC to exit
            break

cap.release()
cv2.destroyAllWindows()