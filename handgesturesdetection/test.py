import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not found!")
    exit()

detector = HandDetector(maxHands=1, detectionCon=0.7)
classifier = Classifier("Model/keras_model.h5", "Model/labels.txt")

offset = 20
imgSize = 300

# Fix labels - remove number prefix
with open("Model/labels.txt", "r") as f:
    labels = [line.strip().split(' ')[-1] for line in f.readlines()]

print(f"Labels loaded: {labels}")

connections = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

while True:
    success, img = cap.read()
    if not success:
        print("Failed to read camera!")
        break

    imgOutput = img.copy()                                              # ← no flip line
    hands, img = detector.findHands(img, draw=False, flipType=True)

    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        x, y, w, h = hand["bbox"]

        # Left/Right Detection
        hand_type = "Left" if lmList[4][0] < lmList[0][0] else "Right"

        # Draw white connections
        for c in connections:
            x1, y1 = lmList[c[0]][0], lmList[c[0]][1]
            x2, y2 = lmList[c[1]][0], lmList[c[1]][1]
            cv2.line(imgOutput, (x1, y1), (x2, y2), (255, 255, 255), 2)

        # Draw red dots
        for lm in lmList:
            cv2.circle(imgOutput, (lm[0], lm[1]), 6, (0, 0, 255), cv2.FILLED)

        # White background
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Safe crop
        y1c = max(0, y - offset)
        y2c = min(img.shape[0], y + h + offset)
        x1c = max(0, x - offset)
        x2c = min(img.shape[1], x + w + offset)
        imgCrop = img[y1c:y2c, x1c:x2c]

        if imgCrop.size != 0:
            aspectRatio = h / w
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

            # Predict
            prediction, index = classifier.getPrediction(imgWhite, draw=False)
            label = labels[index]
            confidence = int(prediction[index] * 100)

            # Prediction box
            cv2.rectangle(imgOutput,
                          (x - 10, y - 70),
                          (x + w + 10, y - 10),
                          (255, 0, 255), cv2.FILLED)

            # Letter + confidence
            cv2.putText(imgOutput, f"{label} {confidence}%",
                        (x, y - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 2)

            # Bounding box
            cv2.rectangle(imgOutput,
                          (x - 10, y - 10),
                          (x + w + 10, y + h + 10),
                          (255, 0, 255), 2)

            # Hand type
            cv2.putText(imgOutput, hand_type,
                        (x - 10, y + h + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 0, 255), 2)

           

    cv2.imshow("Hand Sign Detection", imgOutput)
    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()