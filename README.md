# Automatic Railway Crossing Safety Controller

A prototype of a railway level crossing that closes the gate when a train arrives and raises an alarm if something is stuck on the crossing.

## Overview

- **Gate control:** a servo gate, LEDs and a buzzer driven by an Arduino. Simulated in Tinkercad, with a switch standing in for the camera signal.
- **Obstacle detection:** a camera running a YOLO model detects trains, people, animals and other objects.
- **Current status:** the Tinkercad circuit works and the detection script is provided as `crossing.py`. Connecting the two is the next step.

## Detection logic
| Camera sees | Message |
|---|---|
| No train and no other objects | `NO TRAIN` |
| Object detected without train | `OBJECT DETECTED - NO TRAIN` |
| Train only | `TRAIN - GATE CLOSED` |
| Train and person | `ALARM: PERSON ON TRACK` |
| Train and animal | `ALARM: ANIMAL ON TRACK` |
| Train and vehicle (car, bus, truck, motorcycle, bicycle) | `ALARM: VEHICLE ON TRACK` |
| Train and another object | `ALARM: OBJECT DETECTED` |


## Running YOLO

Requirements: Python 3, a webcam, and an internet connection for the first run.

```bash
pip install ultralytics
python crossing.py
```

The `yolo26n.pt` model downloads automatically on the first run. Press `q` to quit.

On a Raspberry Pi 3B, use a 64-bit OS and expect low frame rates.

## Limitations

- The pretrained model will miss objects and animals it was not trained on.
- Detecting the train with the same camera gives a real train too little time to stop.
- Poor light, fog or dust can cause missed detections.
- This is an educational prototype and must not be used on a real crossing.

## Future Work

- Detect the train early with sensors placed far from the crossing.
- Send an emergency stop signal to the train when the crossing is blocked.
- Add radar or LiDAR for bad weather and night.
- Train a custom YOLO model on more animals, local vehicles and debris.
- Treat camera or power failure as a danger state, with backup power.
- Keep a safe exit for anyone trapped between the gates.
- Test detection accuracy and response time in the field.
