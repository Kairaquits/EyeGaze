import tkinter as tk
import cv2 as cv
import mediapipe as mp
import numpy as np
import time
from landmarks import initialize_detector, get_landmarks
from features import get_camera_matrix, get_features

# to evaluate tracking with live user gaze (unknown pts)

def track_gaze(model):
    predictions =[]

    window = tk.Tk()
    window.attributes("-fullscreen", True)

    canvas = tk.Canvas(window, bg="black", highlightthickness=0, bd=0)
    canvas.pack(fill="both", expand=True)

    w = window.winfo_screenwidth()
    h = window.winfo_screenheight()

    window.bind("<Escape>", lambda event: window.destroy())

    detector = initialize_detector()
    camera_matrix = None
    cam = cv.VideoCapture(0)

    if not cam.isOpened():
        window.destroy()
        cam.release()
        detector.close()
        return

    # make green dot
    x = w/2
    y = h/2
    r= 15
    dot = canvas.create_oval(x-r, y-r, x+r, y+r, fill="green")

    def move_dot(x,y):
        canvas.coords(dot, x-r, y-r, x+r, y+r)
         
    
    # update dot position based on eye 

    def collect_sample():
            
            nonlocal camera_matrix
    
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
                x,y = model.predict([features])[0]
                predictions.append([x,y])

                if len(predictions)== 10:
                     predictions.pop(0)

                x_avg, y_avg = np.mean(predictions, axis=0)
                move_dot(x_avg,y_avg)
            
            window.after(10, collect_sample)

    window.after(5, collect_sample)
    window.mainloop()

    cam.release()
    detector.close()
    

