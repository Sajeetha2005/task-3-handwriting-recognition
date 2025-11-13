# digit_recognizer_gui_improved.py
# Handwritten Digit Recognizer GUI with improved preprocessing (cropping, centering, padding, dilation)

import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tkinter import *
from PIL import ImageGrab, ImageOps
import cv2
import os

# ---------- Settings ----------
MODEL_PATH = "handwritten_digit_model.h5"
TRAIN_IF_MISSING = False   # set True if you want it to train automatically when model missing
DILATE = True              # whether to thicken strokes (helps very thin drawings)
DILATE_KERNEL = (3,3)      # kernel for dilation
THRESHOLD = 50             # pixel threshold (0-255) to detect ink

# ---------- Train or load model ----------
if not os.path.exists(MODEL_PATH):
    if not TRAIN_IF_MISSING:
        raise FileNotFoundError(f"Model not found at '{MODEL_PATH}'. Set TRAIN_IF_MISSING=True to train automatically or place the file.")
    print("Training new model (this may take a while)...")
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
        MaxPooling2D((2,2)),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=5, batch_size=128, validation_split=0.2)
    model.save(MODEL_PATH)
    print("Model trained and saved.")
else:
    model = load_model(MODEL_PATH)
    print("Loaded model:", MODEL_PATH)

# ---------- Preprocessing helper functions ----------
def crop_to_bbox(img_array, thresh=THRESHOLD):
    """
    Given a grayscale numpy array, find bounding box of non-background pixels and crop.
    Background assumed near 0 (black) or near 255 (white) depending on input.
    We will expect white ink on black background (inverted earlier).
    """
    # img_array expected 2D (0..255), white ink = high values
    coords = np.column_stack(np.where(img_array > thresh))
    if coords.size == 0:
        return img_array  # nothing drawn
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)
    return img_array[y0:y1+1, x0:x1+1]

def resize_and_pad(img, size=28, pad=4):
    """
    Resize image to fit into (size-pad*2)x(size-pad*2) box preserving aspect ratio,
    then pad to final size.
    """
    h, w = img.shape
    # target internal box (MNIST like) = 20x20 if pad=4
    target = size - 2*pad
    if h > w:
        new_h = target
        new_w = max(1, int(round((w * target) / h)))
    else:
        new_w = target
        new_h = max(1, int(round((h * target) / w)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # pad to center
    pad_top = (size - new_h) // 2
    pad_bottom = size - new_h - pad_top
    pad_left = (size - new_w) // 2
    pad_right = size - new_w - pad_left
    padded = np.pad(resized, ((pad_top, pad_bottom), (pad_left, pad_right)), mode='constant', constant_values=0)
    return padded

def center_image(img):
    """
    Center image mass to the center of the 28x28 frame using image moments and affine shift.
    """
    cy, cx = ndcenter(img)
    # desired center
    rows, cols = img.shape
    shiftx = np.round(cols/2.0 - cx).astype(int)
    shifty = np.round(rows/2.0 - cy).astype(int)
    M = np.float32([[1, 0, shiftx], [0, 1, shifty]])
    shifted = cv2.warpAffine(img, M, (cols, rows), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return shifted

def ndcenter(img):
    """
    Compute center of mass (cx, cy) for white pixels (non-zero)
    Returns (cy, cx)
    """
    total = np.sum(img)
    if total == 0:
        return img.shape[0]//2, img.shape[1]//2
    # use coordinates where pixel > 0
    indices = np.indices(img.shape)
    y_coords = indices[0]
    x_coords = indices[1]
    cx = (img * x_coords).sum() / total
    cy = (img * y_coords).sum() / total
    return cy, cx

def preprocess_img(pil_image):
    """
    Input: PIL grayscale image of canvas area (mode 'L').
    Output: 28x28 numpy array normalized (0..1), ready for model
    Steps:
    - invert (so digit = white)
    - convert to numpy
    - crop bounding box
    - optional dilation to thicken strokes
    - resize & pad to 28x28 (20x20 internal)
    - center by mass
    - normalize to 0..1
    """
    # ensure grayscale
    img = pil_image.convert('L')
    # invert: we expect white digit on black background
    img = ImageOps.invert(img)
    arr = np.array(img)

    # threshold small values to remove noise
    _, arr = cv2.threshold(arr, THRESHOLD, 255, cv2.THRESH_TOZERO)

    # crop to bbox
    cropped = crop_to_bbox(arr, thresh=THRESHOLD)

    # if nothing drawn, return zeros
    if cropped.size == 0:
        return np.zeros((28,28), dtype=np.float32)

    # optional dilation (thicken strokes)
    if DILATE:
        kernel = np.ones(DILATE_KERNEL, np.uint8)
        cropped = cv2.dilate(cropped, kernel, iterations=1)

    # resize & pad to 28x28
    final = resize_and_pad(cropped, size=28, pad=4)

    # center by mass
    final = center_image(final)

    # final normalization 0..1
    final = final.astype(np.float32) / 255.0
    return final

# ---------- TKINTER GUI ----------
root = Tk()
root.title("Digit Recognizer — Improved Preprocessing")
root.geometry("420x500")
root.configure(bg="#222")

label = Label(root, text="Draw a Digit (0–9)", font=("Helvetica", 18, "bold"), fg="white", bg="#222")
label.pack(pady=8)

canvas = Canvas(root, width=300, height=300, bg='black', bd=4, relief="ridge")
canvas.pack(pady=8)

result_label = Label(root, text="Prediction: ", font=("Helvetica", 16), fg="#00FFAA", bg="#222")
result_label.pack(pady=6)

# draw
def draw(event):
    x1, y1 = (event.x - 8), (event.y - 8)
    x2, y2 = (event.x + 8), (event.y + 8)
    canvas.create_oval(x1, y1, x2, y2, fill='white', outline='white')

canvas.bind("<B1-Motion>", draw)

# predict
def predict_digit():
    # capture canvas
    x = root.winfo_rootx() + canvas.winfo_x()
    y = root.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()
    pil_img = ImageGrab.grab(bbox=(x, y, x1, y1)).convert('L')

    proc = preprocess_img(pil_img)         # 28x28 float array 0..1
    inp = proc.reshape(1, 28, 28, 1)

    pred = model.predict(inp)
    digit = int(np.argmax(pred))
    confidence = float(np.max(pred)) * 100.0

    # update label (also show confidence)
    result_label.config(text=f"Prediction: {digit}  (Confidence: {confidence:.1f}%)")

    # optionally show the processed 28x28 as a small popup for debugging
    show_processed(proc)

def show_processed(proc):
    # scale to 0..255 and show in a small window using OpenCV (optional)
    img8 = (proc * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
    cv2.imshow("Processed (28x28) fed to model", cv2.resize(img_bgr, (200,200), interpolation=cv2.INTER_NEAREST))
    # cv2.waitKey(1)  # showing window; user can close it manually

def clear_canvas():
    canvas.delete("all")
    result_label.config(text="Prediction: ")

btn_predict = Button(root, text="Predict Digit", command=predict_digit, font=("Helvetica", 14),
                     bg="#0077FF", fg="white", width=16)
btn_predict.pack(pady=6)

btn_clear = Button(root, text="Clear Canvas", command=clear_canvas, font=("Helvetica", 14),
                   bg="#FF4444", fg="white", width=16)
btn_clear.pack(pady=6)

note = Label(root, text="Tip: Draw bold, centered digits. Use Clear to retry.\nIf predictions are still wrong, try thicker strokes or retrain with augmented drawings.",
             font=("Helvetica", 9), fg="lightgray", bg="#222")
note.pack(pady=6)

root.mainloop()
