import cv2
import mediapipe as mp

print("✅ Starting real-time gesture recognition...")

# --- Load MediaPipe Gesture Recognizer ---
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = r"C:\Users\hp\Desktop\hgr\gesture_recognizer.task"

options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE
)
recognizer = GestureRecognizer.create_from_options(options)

# --- Open camera ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not accessible. Check privacy settings or other apps using it.")
    exit()

print("✅ Camera opened. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame.")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Run recognition
    result = recognizer.recognize(mp_image)

    # Draw gesture name
    if result.gestures:
        gesture = result.gestures[0][0]
        gesture_name = gesture.category_name
        confidence = gesture.score
        cv2.putText(
            frame,
            f"{gesture_name} ({confidence:.2f})",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    cv2.imshow("Gesture Recognition", frame)
    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
