import cv2
import os
import numpy as np

def run():
    X = []
    y = []

    pos_dir = "data/pos"
    neg_dir = "data/neg"

    if not os.path.exists(pos_dir) or not os.path.exists(neg_dir):
        raise RuntimeError("Training data folders missing")

    for f in os.listdir(pos_dir):
        path = os.path.join(pos_dir, f)
        hog = np.load(path)
        if hog.size == 0:
            continue
        X.append(hog.flatten())
        y.append(1)

    for f in os.listdir(neg_dir):
        path = os.path.join(neg_dir, f)
        hog = np.load(path)
        if hog.size == 0:
            continue
        X.append(hog.flatten())
        y.append(-1)

    if len(X) < 5:
        raise RuntimeError("Not enough training samples")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)

    print("Training samples:", X.shape)
    print("Labels:", y.shape)

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 1000, 1e-6))

    svm.train(X, cv2.ml.ROW_SAMPLE, y)

    os.makedirs("models", exist_ok=True)
    svm.save("models/bottle_svm.yml")

    print("Model trained and saved to models/bottle_svm.yml")


if __name__ == "__main__":
    run()
