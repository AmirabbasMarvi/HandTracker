import cv2
import mediapipe as mp

# ماژول‌های Mediapipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# باز کردن دوربین
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # برعکس کردن تصویر برای نمایش بهتر
        frame = cv2.flip(frame, 1)

        # تبدیل BGR به RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # پردازش تصویر
        result = hands.process(rgb_frame)

        # رسم نقاط
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        cv2.imshow('MediaPipe Hands', frame)
        if cv2.waitKey(1) & 0xFF == 27:  # دکمه ESC برای خروج
            break

cap.release()
cv2.destroyAllWindows()
