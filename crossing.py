
import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
camera = cv2.VideoCapture(0)

animals = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe"
}

vehicles = {
    "car", "bus", "truck", "motorcycle", "bicycle"
}

while True:
    ret, frame = camera.read()

    if not ret:
        print("Camera not working")
        break

    result = model(frame, conf=0.5, verbose=False)[0]

    found = {
        result.names[int(c)]
        for c in result.boxes.cls
    }

    train = "train" in found
    people = "person" in found

    detected_animals = found & animals
    detected_vehicles = found & vehicles

    others = found - {"train"}
    stuck = bool(others)

    print("TRAIN:", int(train), "STUCK:", int(stuck))

    if train and people:
        text = "ALARM: PERSON ON TRACK"
        color = (0, 0, 255)

    elif train and detected_animals:
        text = "ALARM: ANIMAL ON TRACK"
        color = (0, 128, 255)

    elif train and detected_vehicles:
        text = "ALARM: VEHICLE ON TRACK"
        color = (255, 0, 255)

    elif train and others:
        text = "ALARM: OBJECT DETECTED"
        color = (255, 0, 0)

    elif train:
        text = "TRAIN - GATE CLOSED"
        color = (0, 255, 255)

    elif stuck:
        text = "OBJECT DETECTED - NO TRAIN"
        color = (0, 165, 255)

    else:
        text = "NO TRAIN"
        color = (0, 255, 0)

    frame = result.plot()

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    cv2.imshow("Crossing Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
