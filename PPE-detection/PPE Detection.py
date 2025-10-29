from ultralytics import YOLO
import cv2
import cvzone
import math

# --- CONFIGURATION ---
# CRITICAL FIX: Added 'r' before the path string to fix the Windows 'unicodeescape' SyntaxError.
VIDEO_PATH = r"C:\Users\ravid\PycharmProjects\python_new_project\PPE-detection\PPE.mp4"
WEIGHTS_PATH = "ppe.pt"  # Assuming this file is in the same directory as the script.

# --- INITIALIZATION ---
cap = cv2.VideoCapture(VIDEO_PATH)

# Check if video opened successfully
if not cap.isOpened():
    print(f"Error: Could not open video file at path: {VIDEO_PATH}")
    # Also check if the path itself is correct by printing the raw string
    print(f"Path used: {VIDEO_PATH}")
    exit()

model = YOLO(WEIGHTS_PATH)

classNames = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone',
              'Safety Vest', 'machinery', 'vehicle']
myColor = (0, 0, 255)  # Default color

# --- MAIN LOOP ---
while True:
    success, img = cap.read()

    # 1. CRITICAL: Break the loop if the video ends (success is False)
    if not success:
        print("\nVideo stream ended. Looping video for demonstration.")
        # Optional: Rewind video to start for continuous looping (only works if video opened)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue
        # If you don't want looping, just use 'break' instead of the above two lines.

    # Setting stream=True is efficient for video/webcam processing
    results = model(img, stream=True)

    # Reset myColor for each frame's background
    myColor = (0, 0, 255)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Bounding Box Coordinates (Casting to int is required)
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            w, h = x2 - x1, y2 - y1

            # Confidence
            conf = math.ceil((box.conf[0] * 100)) / 100

            # Class Name
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            if conf > 0.5:
                # Set color based on safety status
                if 'NO-' in currentClass:
                    myColor = (0, 0, 255)  # Red for unsafe
                elif currentClass in ['Hardhat', 'Safety Vest', 'Mask']:
                    myColor = (0, 255, 0)  # Green for safe
                else:
                    myColor = (255, 0, 0)  # Blue for other objects

                # Draw text and bounding box
                cvzone.putTextRect(img, f'{currentClass} {conf:.2f}',
                                   (max(0, x1), max(35, y1)), scale=1, thickness=1, colorB=myColor,
                                   colorT=(255, 255, 255), colorR=myColor, offset=5)
                cv2.rectangle(img, (x1, y1), (x2, y2), myColor, 3)

    # 2. Display the frame
    # We use a simple window title here, NOT a file path.
    cv2.imshow("PPE Detection Output", img)

    # 3. Handle Exit: 'q' key press or window close
    # waitKey(1) is necessary for smooth video playback (waits 1ms)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- CLEANUP ---
cap.release()
cv2.destroyAllWindows()
print("Video processing finished and windows closed.")