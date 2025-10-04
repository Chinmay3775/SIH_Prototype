from ultralytics import YOLO
import cv2

# Load trained model (downloaded from Colab)
model = YOLO("best1.pt")  # put path to your .pt file
conf_thresh = 0.5

# Open local webcam
cap = cv2.VideoCapture(0)  # 0 = default webcam

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Run YOLO detection
    results = model(frame, conf=conf_thresh)[0]
    annotated = results.plot()  # draw boxes & labels
    
    # Show frame
    cv2.imshow("Real-time Weapon Detection", annotated)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
# from ultralytics import YOLO

# # Load your trained model
# model = YOLO("best.pt")

# # Run validation
# metrics = model.val(data="data.yaml", imgsz=416, batch=8, device='cpu')

# # metrics object contains precision, recall, mAP, F1
# print(metrics)
