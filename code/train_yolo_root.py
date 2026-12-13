from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="/Users/adameisa/Downloads/Root Rot.yolov8/data.yaml",
    epochs=80,
    imgsz=640,
    batch=4,
    name="root_detector"
)


#in this code i trains a YOLOv8 model using the specified dataset and parameters. The model is initialized with the pre-trained weights from "yolov8n.pt". The training process uses the data defined in the "data.yaml" file, runs for 80 epochs, with an image size of 640 pixels and a batch size of 4. The trained model will be saved under the name "root_detector".  