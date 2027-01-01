import tkinter as tk
import random
import cv2 as cv
import mediapipe as mp
import numpy as np
import time
from landmarks import initialize_detector, get_landmarks
from features import get_camera_matrix, get_features

# to evaluate gaze tracking with known points

def evaluate_model(model):

    #EV VARS
    current = 0
    sample_count = 0

    current_prediction = []
    all_predictions = []
    actual_pos = []

    start_time = None
    predicted_dot = None


    window = tk.Tk()
    window.attributes("-fullscreen", True)

    canvas = tk.Canvas(window, bg="black", highlightthickness=0, bd=0)
    canvas.pack(fill="both", expand=True)

    width = window.winfo_screenwidth()
    height = window.winfo_screenheight()

    window.bind("<Escape>", lambda event: window.destroy())

    # RAND TEST
    pairs = [
        (random.uniform(width * 0.1, width * 0.9),
            random.uniform(height * 0.1, height * 0.9))
        for i in range(5)
    ]

    detector = initialize_detector()
    camera_matrix = None

    cam = cv.VideoCapture(0)

    if not cam.isOpened():
        window.destroy()
        cam.release()
        detector.close()
        print("Cannot open camera")
        return

    def show_dot(i):
        x, y = pairs[i]
        r = 40

        return canvas.create_oval(x-r, y-r, x+r, y+r, fill="red")

    def collect_sample():
        nonlocal camera_matrix, sample_count

        if time.monotonic() - start_time >= 15:
            print("Evaluation timed out")
            window.destroy()
            return

        ret, frame = cam.read()

        if not ret:
            window.after(20, collect_sample)
            return

        if camera_matrix is None:
            camera_matrix = get_camera_matrix(frame)

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(time.monotonic() * 1000)
        result = detector.detect_for_video(mp_image, timestamp_ms)

        landmark = get_landmarks(result)
        features = get_features(frame, landmark, camera_matrix)

        if features is not None:
            prediction = model.predict([features])[0]

            current_prediction.append(prediction)
            all_predictions.append(prediction)
            actual_pos.append(pairs[current])

            sample_count += 1

        if sample_count == 60:
            show_prediction()
        else:
            window.after(20, collect_sample)

    def show_prediction():
        nonlocal predicted_dot

        x, y = np.mean(current_prediction, axis=0)

        r = 20

        predicted_dot = canvas.create_oval( x-r, y-r, x+r, y+r, fill="green")

        print("Actual:", pairs[current])
        print("Predicted:", (x, y))

        window.after(2000, next_dot)

    def next_dot():
        nonlocal current, dot, sample_count

        canvas.delete(dot)
        canvas.delete(predicted_dot)

        current_prediction.clear()
        sample_count = 0

        current += 1

        if current < len(pairs):
            dot = show_dot(current)
            window.after(2000, start_collection)
        else:
            window.destroy()

    def start_collection():
        nonlocal start_time

        start_time = time.monotonic()
        collect_sample()

   #EVAL
    dot = show_dot(current)

    window.after(1500, start_collection)

    window.mainloop()

    cam.release()
    detector.close()

    if len(all_predictions) == len(pairs) * 60:
        print("ev complete")
        return np.array(all_predictions), np.array(actual_pos)

    print("ev incomplete")
    return None