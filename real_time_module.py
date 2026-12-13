import cv2
import os
import numpy as np
from ultralytics import YOLO

# Load the trained YOLO model
model = YOLO(r'C:\Graduation Project\output\custom_yolo_training\weights\best.pt')  # Replace with the path to your trained weights

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Unable to read camera feed")

output_dir = 'C:\\Graduation Project'
os.makedirs(output_dir, exist_ok=True)

img_counter = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

    for result in results:
        result_image = result.plot()

    cv2.imshow('YOLO Object Detection', result_image)

    k = cv2.waitKey(1)
    if k % 256 == 27:  # Escape key
        print("Escape hit, closing...")
        break
    elif k % 256 == ord('s'):  # 's' key
        img_name = os.path.join(output_dir, "opencv_frame_{}.png".format(img_counter))
        cv2.imwrite(img_name, result_image)
        print("{} written!".format(img_name))
        img_counter += 1

cap.release()
cv2.destroyAllWindows()
