import cv2
import numpy as np
from ultralytics import YOLO
import cvzone
import math
from Sort import Sort
import os

# ===================== Paths =====================
BASE_DIR = r"C:\Users\ravid\PycharmProjects\python_new_project\Car-counter"
VIDEO_PATH = os.path.join(BASE_DIR, "1900-151662242_large.mp4")
GRAPHICS_PATH = os.path.join(BASE_DIR, "graphics.png")
MASK_PATH = os.path.join(BASE_DIR, "mask.png")
YOLO_WEIGHTS = os.path.join(BASE_DIR, "../Yolo-Weights/yolov8n.pt")

# ===================== Load Video =====================
cap = cv2.VideoCapture(VIDEO_PATH)

# ===================== Load YOLO model =====================
model = YOLO(YOLO_WEIGHTS)

# ===================== Class Names =====================
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]

# ===================== Load or create Mask =====================
if os.path.exists(MASK_PATH):
    mask = cv2.imread(MASK_PATH)
else:
    print("[INFO] mask.png not found. Creating mask automatically...")
    ret, frame = cap.read()
    if not ret:
        print("Cannot read video to create mask.")
        exit()
    mask = np.zeros_like(frame)
    # Example polygon for road area — change coordinates according to your video
    pts = np.array([[100,300],[600,300],[600,500],[100,500]], np.int32)
    pts = pts.reshape((-1,1,2))
    cv2.fillPoly(mask, [pts], (255,255,255))
    cv2.imwrite(MASK_PATH, mask)
    print("[INFO] mask.png created and saved!")

# ===================== Tracker =====================
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)

# ===================== Counting Line =====================
limits = [400, 297, 673, 297]  # x1, y1, x2, y2
totalCount = []

# ===================== Main Loop =====================
while True:
    success, img = cap.read()
    if not success:
        break

    # Apply mask
    imgRegion = cv2.bitwise_and(img, mask)

    # Overlay graphics
    imgGraphics = cv2.imread(GRAPHICS_PATH, cv2.IMREAD_UNCHANGED)
    img = cvzone.overlayPNG(img, imgGraphics, (0, 0))

    # YOLO Detection
    results = model(imgRegion, stream=True)

    detections = np.empty((0,5))

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            if currentClass in ["car", "truck", "bus", "motorbike"] and conf > 0.3:
                currentArray = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, currentArray))

    # Update Tracker
    resultsTracker = tracker.update(detections)

    # Draw counting line
    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0,0,255), 5)

    for result in resultsTracker:
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        w, h = x2 - x1, y2 - y1

        # Draw box and ID
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255,0,255))
        cvzone.putTextRect(img, f' {int(id)}', (max(0,x1), max(35,y1)), scale=2, thickness=3, offset=10)

        # Center point
        cx, cy = x1 + w//2, y1 + h//2
        cv2.circle(img, (cx, cy), 5, (255,0,255), cv2.FILLED)

        # Counting
        if limits[0] < cx < limits[2] and limits[1]-15 < cy < limits[1]+15:
            if id not in totalCount:
                totalCount.append(id)
                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0,255,0), 5)

    # Show total count
    cv2.putText(img, str(len(totalCount)), (255,100), cv2.FONT_HERSHEY_PLAIN, 5, (50,50,255), 8)

    # Display
    cv2.imshow("Vehicle Counter", img)
    if cv2.waitKey(2) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
