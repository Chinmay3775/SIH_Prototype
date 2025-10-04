import cv2
from inference_sdk import InferenceHTTPClient

# Initialize Roboflow client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="aY64LDRpTHHj1eyRenyb"   # replace with your key
)

MODEL_ID = "weapon-detection-cctv-v3-dataset/1"

# Open webcam (0 = default webcam, change to 1 if you have multiple)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Save the frame temporarily
    cv2.imwrite("temp.jpg", frame)

    # Send frame to Roboflow API
    result = CLIENT.infer("temp.jpg", model_id=MODEL_ID)

    # Draw bounding boxes
    if "predictions" in result:
        for pred in result["predictions"]:
            x, y, w, h = int(pred["x"]), int(pred["y"]), int(pred["width"]), int(pred["height"])
            class_name = pred["class"]
            conf = pred["confidence"]

            # Draw rectangle & label
            cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), (0, 255, 0), 2)
            cv2.putText(frame, f"{class_name} {conf:.2f}", (x - w//2, y - h//2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Show result
    cv2.imshow("Weapon Detection (Roboflow)", frame)

    # Quit with "q"
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
