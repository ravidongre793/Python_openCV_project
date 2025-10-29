from ultralytics import YOLO
import cv2
import os # To handle file paths cleanly

# --- Configuration ---
IMAGE_PATH = r"C:\Users\ravid\PycharmProjects\python_new_project\Running-yolo\Images\P_20161211_141214.png"
WEIGHTS_PATH = '../Yolo-weights/yolov8l.pt'
OUTPUT_DIR = 'detected_images' # Output folder name

# --- 1. Model Execution ---
model = YOLO(WEIGHTS_PATH)

# Run detection (show=True still works for immediate display)
results = model(source=IMAGE_PATH, show=True)

# --- 2. Saving the Detected Image (THE FIX) ---

# सुनिश्चित करें कि आउटपुट फ़ोल्डर मौजूद है
os.makedirs(OUTPUT_DIR, exist_ok=True)

# YOLO का रिजल्ट एक लिस्ट (list) होता है, हम पहले रिजल्ट को लेते हैं (index 0)
result = results[0]

# result.plot() डिटेक्टेड बाउंडिंग बॉक्स के साथ इमेज का NumPy array देता है
# इसे OpenCV के लिए BGR फॉर्मेट में बदलें
detected_image_bgr = result.plot()

# फ़ाइल का नाम और पाथ निर्धारित करें
output_filename = os.path.join(OUTPUT_DIR, "detected_output.jpg")

# cv2.imwrite() का उपयोग करके इमेज को सेव करें
# यह सबसे महत्वपूर्ण लाइन है जो इमेज को डिस्क पर राइट (write) करती है।
cv2.imwrite(output_filename, detected_image_bgr)
print(f"\n✅ Detected image successfully saved to: {output_filename}")


# --- 3. Display Control ---
# यह विंडो को तब तक खुला रखता है जब तक आप कोई कुंजी (key) नहीं दबाते
cv2.waitKey(0)
cv2.destroyAllWindows()
