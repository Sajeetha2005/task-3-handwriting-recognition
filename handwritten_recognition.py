# ===============================================
# Handwritten Digit Recognition with Drawing GUI
# Task 3 – CodeAlpha ML Internship Project
# Author: (Your Name)
# ===============================================

# ---------- Imports ----------
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
from tkinter import *
import PIL.ImageGrab as ImageGrab
import os

# ---------- Step 1: Train or Load Model ----------
MODEL_PATH = "handwritten_digit_model.h5"

if not os.path.exists(MODEL_PATH):
    print("Training new model (first time only)...")
    
    # Load dataset
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Normalize
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0

    # Reshape
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)

    # One-hot encode
    y_train = to_categorical(y_train)
    y_test = to_categorical(y_test)

    # Build CNN
    model = Sequential([
        Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1)),
        MaxPooling2D(pool_size=(2,2)),
        Conv2D(64, kernel_size=(3,3), activation='relu'),
        MaxPooling2D(pool_size=(2,2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # Train
    history = model.fit(X_train, y_train, epochs=5, batch_size=128, validation_split=0.2, verbose=1)

    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\nTest Accuracy: {test_acc * 100:.2f}%")

    # Save model
    model.save(MODEL_PATH)
    print(f"Model trained and saved as {MODEL_PATH}")
else:
    print("Loading saved model...")
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")

# ---------- Step 2: Tkinter GUI ----------
root = Tk()
root.title("🖊️ Handwritten Digit Recognition")
root.resizable(0, 0)
root.geometry("400x450")
root.configure(bg="#222")

label = Label(root, text="Draw a Digit (0–9)", font=("Helvetica", 18, "bold"), fg="white", bg="#222")
label.pack(pady=10)

canvas = Canvas(root, width=300, height=300, bg='black', bd=4, relief="ridge")
canvas.pack(pady=10)

# ---------- Step 3: Drawing Function ----------
def draw(event):
    x1, y1 = (event.x - 8), (event.y - 8)
    x2, y2 = (event.x + 8), (event.y + 8)
    canvas.create_oval(x1, y1, x2, y2, fill='white', outline='white')

canvas.bind("<B1-Motion>", draw)

# ---------- Step 4: Prediction Function ----------
result_label = Label(root, text="Prediction: ", font=("Helvetica", 16), fg="#00FFAA", bg="#222")
result_label.pack(pady=10)

def predict_digit():
    # Capture the canvas area
    x = root.winfo_rootx() + canvas.winfo_x()
    y = root.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()

    # Grab and preprocess image
    img = ImageGrab.grab().crop((x, y, x1, y1)).convert('L')
    img = img.resize((28, 28))
    img = np.array(img)
    img = 255 - img  # invert colors
    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)

    # Predict
    pred = model.predict(img)
    digit = np.argmax(pred)
    confidence = np.max(pred) * 100

    result_label.config(text=f"Prediction: {digit}  (Confidence: {confidence:.2f}%)")

# ---------- Step 5: Clear Function ----------
def clear_canvas():
    canvas.delete("all")
    result_label.config(text="Prediction: ")

# ---------- Step 6: Buttons ----------
btn_predict = Button(root, text="Predict Digit", command=predict_digit, font=("Helvetica", 14),
                     bg="#00AAFF", fg="white", width=15)
btn_predict.pack(pady=5)

btn_clear = Button(root, text="Clear Canvas", command=clear_canvas, font=("Helvetica", 14),
                   bg="#FF4444", fg="white", width=15)
btn_clear.pack(pady=5)

# ---------- Step 7: Run Application ----------
root.mainloop()
