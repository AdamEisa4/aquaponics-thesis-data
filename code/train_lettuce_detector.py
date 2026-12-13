"""
Train Lettuce Detection YOLO Model
==================================

What this code does:
--------------------
This script trains a YOLO object detection model for lettuce detection.

Dataset:
--------
The dataset should be downloaded from Roboflow in YOLOv8 format and saved here:

/Users/adameisa/Desktop/PythonProject4/lettuce_detectdataset

The dataset folder should contain:

data.yaml
train/
valid/
test/

How to run:
-----------
From Terminal:

cd /Users/adameisa/Desktop/PythonProject4

python3 train_lettuce_detector.py

Output:
-------
The trained model will be saved in:

/Users/adameisa/Desktop/PythonProject4/runs/detect/lettuce_detector_v2/weights/best.pt
"""

from ultralytics import YOLO


def main():
    # Load a pretrained YOLOv8 nano model
    model = YOLO("yolov8n.pt")

    # Train the model
    model.train(
        data="/Users/adameisa/Desktop/PythonProject4/lettuce_detectdataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        name="lettuce_detector_v2"
    )


if __name__ == "__main__":
    main()