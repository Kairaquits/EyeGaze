import tkinter as tk
from tkinter import messagebox
import time

from main.landmarks import initialize_detector
from main.camera import initialize_camera, process_frame


# add instruction text as popup later

def initialize_window():
    
    window = tk.Tk()
    window.attributes('-fullscreen', True)
    canvas = tk.Canvas(window, bg="black", highlightthickness=0, bd=0 )
    canvas.pack( fill ="both", expand="true")

    window.bind("<Escape>", lambda event: window.destroy())

    width = window.winfo_screenwidth()
    height = window.winfo_screenheight()

    return window, canvas, width, height


def generate_positions(width, height):

    x_pos = [width * 0.05, width * 0.5, width * 0.95]
    y_pos = [height * 0.05, height * 0.5, height * 0.95]

    pairs = [(x, y) for y in y_pos for x in x_pos]

    return pairs

    

def show_dot(canvas, pairs, i):
    x,y = pairs[i]
    r = 30
    
    dot = canvas.create_oval( x-r, y-r, x+r, y+r, fill="red")

    return dot


def calibrate():
    
    current = 0
    sample_count = 0
    start_time = None
    camera_matrix = None

    X = []
    y = []

    detector = initialize_detector()
    cam = initialize_camera()

    if cam is None:
        detector.close()
        return None

    window, canvas, width, height = initialize_window()
    pairs = generate_positions(width, height)

    def collect_sample():
        nonlocal camera_matrix, sample_count

        elapsed_time = time.monotonic() - start_time

        if elapsed_time >= 15:
            messagebox.showerror(
                "Calibration Failed",
                "Unable to collect 60 valid samples within 15 seconds.",
                parent=window
            )
            window.destroy()
            return

        frame, landmark, features, camera_matrix = process_frame( cam, detector, camera_matrix)

        if features is not None:
            X.append(features)
            y.append(pairs[current])
            sample_count += 1

        if sample_count == 60:
            sample_count = 0
            next_dot()
        else:
            window.after(20, collect_sample)

    
    def clicked(event):
        nonlocal start_time

        start_time = time.monotonic()
        canvas.tag_unbind(dot, "<Button-1>")
        window.after(300, collect_sample)



    def next_dot():
        nonlocal current, dot

        canvas.delete(dot)
        current += 1

        if current < len(pairs):
            dot = show_dot(canvas, pairs, current)
            canvas.tag_bind(dot, "<Button-1>", clicked)
        else:
            window.after(50, window.destroy)

        
    dot = show_dot(canvas, pairs, current)
    canvas.tag_bind(dot, "<Button-1>", clicked)

    window.mainloop()

    cam.release()
    detector.close()

    if len(X) == 540 and len(y) == 540:
        print("Calibration complete")
        return X,y, width, height
    
    print("Calibration incomplete")
    return None
