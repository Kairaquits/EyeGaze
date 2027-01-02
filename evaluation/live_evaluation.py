import numpy as np
from main.landmarks import initialize_detector
from main.camera import initialize_camera, process_frame
from main.calibration import initialize_window

# live green dot following gaze

def track_gaze(model):
    predictions = []
    camera_matrix = None

    detector = initialize_detector()
    cam = initialize_camera()

    if cam is None:
        detector.close()
        return

    window, canvas, w, h = initialize_window()

    x = w / 2
    y = h / 2
    r = 15

    dot = canvas.create_oval(
        x-r, y-r, x+r, y+r, fill="green"
    )

    def move_dot(x, y):
        canvas.coords(dot, x-r, y-r, x+r, y+r)

    def collect_sample():
        nonlocal camera_matrix

        frame, landmark, features, camera_matrix = process_frame(
            cam, detector, camera_matrix
        )

        if features is not None:
            x, y = model.predict([features])[0]
            predictions.append([x, y])

            if len(predictions) > 10:
                predictions.pop(0)

            x_avg, y_avg = np.mean(predictions, axis=0)
            x_avg = np.clip(x_avg, 0, w - 1)
            y_avg = np.clip(y_avg, 0, h - 1)

            move_dot(x_avg, y_avg)

        window.after(10, collect_sample)

    window.after(5, collect_sample)
    window.mainloop()

    cam.release()
    detector.close()