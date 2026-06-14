import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1, detectionCon=0.7)

# Settings
offset = 20
imgSize = 300
folder = "Data/Y"
counter = 0

# Hand Connections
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
        break

    img = cv2.flip(img, 1)
    hands, img = detector.findHands(img, draw=False, flipType=False)

    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        x, y, w, h = hand["bbox"]

        # Manual Left/Right Detection
        wrist_x = lmList[0][0]
        thumb_x = lmList[4][0]
        hand_type = "Right" if thumb_x < wrist_x else "Left"

        # Draw White Connections
        for c in connections:
            x1, y1 = lmList[c[0]][0], lmList[c[0]][1]
            x2, y2 = lmList[c[1]][0], lmList[c[1]][1]
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 2)

        # Draw Red Landmarks
        for lm in lmList:
            cv2.circle(img, (lm[0], lm[1]), 6, (0, 0, 255), cv2.FILLED)

        # Bounding Box
        cv2.rectangle(img, (x - 10, y - 10),
                      (x + w + 10, y + h + 10), (255, 0, 255), 2)

        # Label
        cv2.putText(img, hand_type, (x - 10, y - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        # White Background Image
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Safe Crop
        y1c = max(0, y - offset)
        y2c = min(img.shape[0], y + h + offset)
        x1c = max(0, x - offset)
        x2c = min(img.shape[1], x + w + offset)
        imgCrop = img[y1c:y2c, x1c:x2c]

        # Aspect Ratio Resize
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

        cv2.imshow("ImageCrop", imgCrop)
        cv2.imshow("ImageWhite", imgWhite)

    cv2.imshow("Image", img)
    key = cv2.waitKey(1)

    if key == ord("s"):
        counter += 1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg', imgWhite)
        print(f"Saved: {counter}")

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()