import tkinter as tk
from tkinter import messagebox
import cv2 as cv
import sys
import time 
import mediapipe as mp
from landmarks import initialize_detector, get_landmarks
from features import get_camera_matrix, get_features
from model import train_model
from evaluation import evaluate_model
from live_evaluation import track_gaze
from tracking import bg_track


import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from model import train_model

window = tk.Tk()
window.attributes('-fullscreen', True)
canvas = tk.Canvas(window, bg="black", highlightthickness=0, bd=0 )
canvas.pack( fill ="both", expand="true")

window.bind("<Escape>", lambda event: window.destroy())

width = window.winfo_screenwidth()
height = window.winfo_screenheight()

x_pos = [width * 0.1, width * 0.5, width * 0.9]
y_pos = [height * 0.1, height * 0.5, height * 0.9]

pairs = [(x, y) for y in y_pos for x in x_pos]

current = 0


def show_dot(i):
    x,y = pairs[i]
    r = 40
    
    dot = canvas.create_oval( x-r, y-r, x+r, y+r, fill="red")

    return dot


def collect_sample(): # modularize with main later
    global camera_matrix, sample_count
    elapsed_time = time.monotonic() - start_time

    if elapsed_time>= 15:
        messagebox.showerror( "Calibration Failed", "Unable to collect 30 valid samples within 15 seconds.", parent=window)
        window.destroy()
        return

    ret, frame = cam.read()

    if not ret:
        print("Frame capture unsuccessful")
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

    if features:
        X.append(features) # user webcam measurements
        y.append(pairs[current]) # where the user is meant to look (dot coords)
        sample_count +=1

    if sample_count == 60:
        sample_count = 0 
        next_dot()
    else:
        window.after(20, collect_sample)



def clicked(event):
    global start_time

    start_time = time.monotonic()
    canvas.tag_unbind(dot, "<Button-1>")
    window.after(300, collect_sample)



def next_dot():
    global current, dot

    canvas.delete(dot)
    current += 1

    if current < len(pairs):
        dot = show_dot(current)
        canvas.tag_bind(dot, "<Button-1>", clicked)
    else:
        window.after(50, window.destroy)
    

canvas.create_text(
    width / 2, 50,
    text="Look at the dot, click it, and wait a couple seconds",
    fill="white",
    font=("Arial", 20)
)

dot = show_dot(current)
canvas.tag_bind(dot, "<Button-1>", clicked)

camera_matrix = None
detector = initialize_detector()
X = []
y=[]
sample_count = 0
start_time = None


cam = cv.VideoCapture(0)

if not cam.isOpened():
    sys.exit("Cannot open cam")

window.mainloop()

cam.release()
detector.close()

if len(X) == 540 and len(y) == 540:
    model = train_model(X, y)

    print("Calibration complete")
    print("Starting evaluation")

    gaze_data = bg_track(model)

    print(gaze_data)

else:
    print("Calibration incomplete")
