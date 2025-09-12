# batch433
#### License Plate Detection & Recognition 🚘🔍
This project detects license plates in an image using a custom-trained YOLO model and extracts the text using EasyOCR.

#### Requirements
Install the following dependencies:

pip install ultralytics opencv-python matplotlib easyocr

#### Project Structure
project/
│── license_plate_detector (1).pt   # Trained YOLO model
│── img.jpeg                        # Input image
│── main.py                         # Python script
│── README.md                       # Documentation


#### Usage
1.Clone / create your project folder
Place your YOLO model (license_plate_detector (1).pt) and test image (img.jpeg) inside the folder.

2.Run the script
python main.py


3.What the script does:
Loads the trained YOLO model
Detects license plates in the input image
Crops each detected plate region
Runs OCR on cropped plates using EasyOCR
Prints detected text with confidence scores
Displays cropped license plate(s)


####Code Explanation
1. Import dependencies
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import easyocr

2. Load YOLO model
model = YOLO("license_plate_detector (1).pt")

3. Run detection
results = model.predict(source="img.jpeg")

4. Read input image
img2 = cv2.imread("img.jpeg")

5. Initialize EasyOCR
reader = easyocr.Reader(['en'])

6. Loop through detected bounding boxes
if len(results[0].boxes) > 0:
    for (x1, y1, x2, y2) in results[0].boxes.xyxy.cpu().numpy().astype(int):
        crop = img2[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

7. Show cropped license plate
plt.imshow(crop_rgb)
plt.axis("off")
plt.show()

8. OCR on cropped plate
ocr_result = reader.readtext(crop_rgb)
for (bbox, text, prob) in ocr_result:
    print(f"Detected Plate: {text} (Confidence: {prob:.2f})")

9. If no plate detected
else:
    print("No license plate detected.")

#### Example Output
Detected Plate: AP28DS1234 (Confidence: 0.89)

Detected Plate: KA05MH5678 (Confidence: 0.92)

