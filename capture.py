import cv2, os
import numpy as np

HOG = cv2.HOGDescriptor()

def run():
    os.makedirs("data/pos", exist_ok=True)
    os.makedirs("data/neg", exist_ok=True)

    cap = cv2.VideoCapture(0)

    count = 0
    neg_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = w//2-100, h//2-150, w//2+100, h//2+150
        roi = frame[y1:y2, x1:x2]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64,128))
        hog = HOG.compute(resized)

        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,"SPACE: bottle | S: save | Q: quit",(20,30),
                    cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
        cv2.imshow("Capture",frame)

        key = cv2.waitKey(1)&0xFF

        if key == ord(' '):
            np.save(f"data/pos/{count}.npy", hog)
            count += 1
            print("Captured bottle",count)

        elif key == ord('s'):
            break

        else:
            if neg_count % 10 == 0:
                np.save(f"data/neg/{neg_count}.npy", hog)
            neg_count += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Capture finished") 
