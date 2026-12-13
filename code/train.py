from ultralytics import YOLO

# הנתיב אל קובץ ה-yaml שלך (יכול להיות 'data.yaml' או הנתיב המלא)
data_yaml = 'C:/Users/Adam/Desktop/Lettuce model.v1i.yolov8/data.yaml'
  # לדוג' 'C:/Users/youruser/my_dataset/data.yaml'

# בחר מודל בסיסי (אפשר גם 'yolov8n.pt' או 'yolov8m.pt' וכו')
model = YOLO('yolov8n.pt')

# אימון המודל
model.train(data=data_yaml, epochs=100, imgsz=640)  # אפשר להוריד epochs ל-50 כדי להתחיל מהר

# שמירת המשקלים (weights) של המודל המאומן תהיה בתיקיה 'runs/detect/...' עם קובץ best.pt
