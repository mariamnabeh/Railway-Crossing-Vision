import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.ObjectDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path="efficientdet_lite0.tflite"
    ),
    score_threshold=0.5
)

detector = vision.ObjectDetector.create_from_options(options)
camera = cv2.VideoCapture(0)

targets = {"person", "car", "train"}

while True:
    ret, frame = camera.read()

    if not ret:
        print("Camera not working")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(image)

    found = {
        d.categories[0].category_name
        for d in result.detections
    } & targets

    train = "train" in found
    stuck = "person" in found or "car" in found

    print("TRAIN:", int(train), "STUCK:", int(stuck))

    if train and stuck:
        text = "ALARM: OBJECT STUCK"
        color = (0, 0, 255)
    elif train:
        text = "TRAIN - GATE CLOSED"
        color = (0, 255, 255)
    else:
        text = "NO TRAIN"
        color = (0, 255, 0)

    cv2.putText(frame, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow("Crossing Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
detector.close()
cv2.destroyAllWindows()