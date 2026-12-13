from ultralytics import YOLO
import cv2

model_path = r'C:\Users\Adam\Desktop\PythonProject4\runs\detect\train2\weights\best.pt'
image_path = r'C:\Users\Adam\Desktop\dji photo\2505205\system1\DJI_20250525103021_0123_D.JPG'

model = YOLO(model_path)
img = cv2.imread(image_path)
img_draw = img.copy()

# הרץ את המודל
results = model(img)

height, width = img.shape[:2]

for i, box in enumerate(results[0].boxes):
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    conf = float(box.conf[0])
    # טיפול בשוליים
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))
    # צייר תיבה על כל חסה
    cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img_draw, f'{i+1} ({conf:.2f})', (x1, max(y1-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # שמירת crop לכל חסה (לא חובה להציג!)
    lettuce_crop = img[y1:y2, x1:x2]
    cv2.imwrite(f'lettuce_{i+1}.jpg', lettuce_crop)

# שמור והצג את כל התמונה עם התיבות
cv2.imwrite('lettuce_detected.jpg', img_draw)
cv2.imshow('Detected Lettuces', img_draw)  # הצג את **כל** התמונה!
cv2.waitKey(0)
cv2.destroyAllWindows()
