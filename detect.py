import cv2
import numpy as np
import os
from counter import BottleCounter

HOG = cv2.HOGDescriptor()

MODEL_PATH = "models/bottle_svm.yml"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Model not found. Run train.py first.")

svm = cv2.ml.SVM_load(MODEL_PATH)

def run():
    cap = cv2.VideoCapture(0)
    counter = BottleCounter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = w//2-100, h//2-150, w//2+100, h//2+150
        roi = frame[y1:y2, x1:x2]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64,128))
        hog = HOG.compute(resized).reshape(1,-1)

        result = svm.predict(hog)[1][0][0]
        detected = result == 1

        counter.update(detected)

        color = (0,255,0) if detected else (200,200,200)
        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
        cv2.putText(frame,f"COUNT: {counter.total_count}",(20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

        cv2.imshow("Bottle Counter",frame)
        if cv2.waitKey(1)&0xFF==ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
