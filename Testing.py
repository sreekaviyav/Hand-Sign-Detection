# import cv2
# from cvzone.HandTrackingModule import HandDetector
# from cvzone.ClassificationModule import Classifier
# import numpy as np
# import math

# # Initialize webcam
# cap = cv2.VideoCapture(0)

# # Hand detector
# detector = HandDetector(maxHands=1)

# # Load both models
# classifier1 = Classifier("Model1/keras_model.h5", "Model1/labels.txt")  # A–M
# classifier2 = Classifier("Model2/keras_model.h5", "Model2/labels.txt")  # N–Z

# # Combined labels for A–Z
# labels = [
#     "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
#     "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"
# ]

# offset = 20
# imgSize = 300

# while True:
#     success, img = cap.read()
#     imgOutput = img.copy()
#     hands, img = detector.findHands(img)

#     if hands:
#         hand = hands[0]
#         x, y, w, h = hand['bbox']

#         # Crop safely (avoid going out of frame)
#         y1 = max(0, y - offset)
#         y2 = min(img.shape[0], y + h + offset)
#         x1 = max(0, x - offset)
#         x2 = min(img.shape[1], x + w + offset)
#         imgCrop = img[y1:y2, x1:x2]

#         imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
#         imgCropShape = imgCrop.shape
#         aspectRatio = h / w

#         try:
#             if aspectRatio > 1:
#                 k = imgSize / h
#                 wCal = math.ceil(k * w)
#                 imgResize = cv2.resize(imgCrop, (wCal, imgSize))
#                 wGap = math.ceil((imgSize - wCal) / 2)
#                 imgWhite[:, wGap:wCal + wGap] = imgResize
#             else:
#                 k = imgSize / w
#                 hCal = math.ceil(k * h)
#                 imgResize = cv2.resize(imgCrop, (imgSize, hCal))
#                 hGap = math.ceil((imgSize - hCal) / 2)
#                 imgWhite[hGap:hCal + hGap, :] = imgResize
#         except:
#             continue  # Skip if resizing/cropping fails

#         # Predictions from both models
#         prediction1, index1 = classifier1.getPrediction(imgWhite, draw=False)
#         prediction2, index2 = classifier2.getPrediction(imgWhite, draw=False)

#         # Get confidence (highest probability)
#         conf1 = max(prediction1)
#         conf2 = max(prediction2)

#         # Choose the model with higher confidence
#         if conf1 > conf2:
#             final_index = index1  # 0–12 → A–M
#         else:
#             final_index = index2 + 13  # shift by 13 for N–Z

#         # Display result
#         cv2.rectangle(imgOutput, (x - offset, y - offset - 50),
#                       (x - offset + 90, y - offset - 50 + 50),
#                       (255, 0, 255), cv2.FILLED)
#         cv2.putText(imgOutput, labels[final_index], (x, y - 26),
#                     cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 255, 255), 2)
#         cv2.rectangle(imgOutput, (x - offset, y - offset),
#                       (x + w + offset, y + h + offset), (255, 0, 255), 4)

#         # Show previews
#         cv2.imshow("ImageCrop", imgCrop)
#         cv2.imshow("ImageWhite", imgWhite)

#     cv2.imshow("Image", imgOutput)
#     cv2.waitKey(1)
















import cv2
import numpy as np
import math
import threading
from tkinter import *
from tkinter import ttk
from PIL import Image, ImageTk
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier

# Load models
classifier1 = Classifier("Model1/keras_model.h5", "Model1/labels.txt")  # A–M
classifier2 = Classifier("Model2/keras_model.h5", "Model2/labels.txt")  # N–Z

# Combined labels A–Z
labels = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"
]

# Initialize camera and detector
cap = None
detector = HandDetector(maxHands=1)
offset = 20
imgSize = 300
running = False

# Tkinter window setup
root = Tk()
root.title("Hand Sign Recognition - VOXHAND")
root.geometry("900x650")
root.configure(bg="#e6f0ff")

style = ttk.Style()
style.configure("TButton", font=("Segoe UI", 12, "bold"), padding=10)

# Title Label
Label(root, text="✋ VOXHAND - Hand Sign Recognition", font=("Segoe UI", 20, "bold"), fg="#003366", bg="#e6f0ff").pack(pady=10)

# Frame for video
video_frame = Label(root, bg="white")
video_frame.pack(pady=20)

# Prediction label
prediction_label = Label(root, text="Prediction: -", font=("Segoe UI", 18, "bold"), fg="#004d99", bg="#e6f0ff")
prediction_label.pack(pady=15)

# Button frame
button_frame = Frame(root, bg="#e6f0ff")
button_frame.pack(pady=15)

# Functions
def start_camera():
    global cap, running
    cap = cv2.VideoCapture(0)
    running = True
    threading.Thread(target=update_frame).start()

def stop_camera():
    global running
    running = False

def close_app():
    global running
    running = False
    if cap:
        cap.release()
    root.destroy()

def update_frame():
    global cap, running

    while running and cap.isOpened():
        success, img = cap.read()
        if not success:
            continue

        imgOutput = img.copy()
        hands, img = detector.findHands(img)

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']

            y1 = max(0, y - offset)
            y2 = min(img.shape[0], y + h + offset)
            x1 = max(0, x - offset)
            x2 = min(img.shape[1], x + w + offset)
            imgCrop = img[y1:y2, x1:x2]

            imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
            aspectRatio = h / w

            try:
                if aspectRatio > 1:
                    k = imgSize / h
                    wCal = math.ceil(k * w)
                    imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                    wGap = math.ceil((imgSize - wCal) / 2)
                    imgWhite[:, wGap:wCal + wGap] = imgResize
                else:
                    k = imgSize / w
                    hCal = math.ceil(k * h)
                    imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                    hGap = math.ceil((imgSize - hCal) / 2)
                    imgWhite[hGap:hCal + hGap, :] = imgResize
            except:
                continue

            # Predictions
            prediction1, index1 = classifier1.getPrediction(imgWhite, draw=False)
            prediction2, index2 = classifier2.getPrediction(imgWhite, draw=False)

            conf1 = max(prediction1)
            conf2 = max(prediction2)
            final_index = index1 if conf1 > conf2 else index2 + 13
            predicted_char = labels[final_index]

            # Update label
            prediction_label.config(text=f"Prediction: {predicted_char}")

            # Draw bounding box
            cv2.rectangle(imgOutput, (x - offset, y - offset),
                          (x + w + offset, y + h + offset), (255, 0, 255), 4)
            cv2.putText(imgOutput, predicted_char, (x, y - 26),
                        cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 0, 255), 2)

        # Convert image for Tkinter
        imgRGB = cv2.cvtColor(imgOutput, cv2.COLOR_BGR2RGB)
        imgPIL = Image.fromarray(imgRGB)
        imgtk = ImageTk.PhotoImage(image=imgPIL)
        video_frame.imgtk = imgtk
        video_frame.configure(image=imgtk)
        video_frame.after(10)

    if cap:
        cap.release()

# Buttons
ttk.Button(button_frame, text="▶ Start Detection", command=start_camera).grid(row=0, column=0, padx=20)
ttk.Button(button_frame, text="⏸ Stop", command=stop_camera).grid(row=0, column=1, padx=20)
ttk.Button(button_frame, text="❌ Exit", command=close_app).grid(row=0, column=2, padx=20)

# Footer
Label(root, text="Developed by Sree Kaviya V | Powered by CNN & MediaPipe", font=("Segoe UI", 10, "italic"), bg="#e6f0ff", fg="#4d4d4d").pack(side=BOTTOM, pady=10)

# Run app
root.mainloop()
