import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model = "efficientdet_lite0.tflite"

options = vision.ObjectDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path=model
    ),
    score_threshold=0.5
)

detector = vision.ObjectDetector.create_from_options(options)

camera = cv2.VideoCapture(0)

targets = {"person", "train", "car"}

while True:
    ret, frame = camera.read()

    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect(image)

    found = {
        detection.categories[0].category_name
        for detection in result.detections
    } & targets

    print(1 if found else 0)

    if found:
        text = ", ".join(sorted(found)).upper() + " DETECTED"
        color = (0, 255, 0)
    else:
        text = "NOTHING DETECTED"
        color = (0, 0, 255)

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("Object Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
detector.close()
cv2.destroyAllWindows()