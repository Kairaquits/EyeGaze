import random
import numpy as np
import time
from main.landmarks import initialize_detector
from main.camera import initialize_camera, process_frame
from main.calibration import initialize_window, show_dot

# to evaluate gaze tracking with known points (validation)

def evaluate_model(model):

    #EV VARS
    current = 0
    sample_count = 0

    current_prediction = []
    all_predictions = []
    actual_pos = []
    accuracy_scores =[]

    start_time = None
    predicted_dot = None

    window, canvas, width, height = initialize_window()

    pairs = [
        (width / 2, height * 0.1),
        (width/2, height/2),
        (width / 2, height * 0.9)
        
        #(random.uniform(width * 0.1, width * 0.9),
        # random.uniform(height * 0.1, height * 0.9))
        #for i in range(5)
    ]

    detector = initialize_detector()
    camera_matrix = None

    cam = initialize_camera()

    if cam is None:
        window.destroy()
        detector.close()
        print("Cannot open camera")
        return

    def collect_sample():
        nonlocal camera_matrix, sample_count

        if time.monotonic() - start_time >= 15:
            print("Evaluation timed out")
            window.destroy()
            return

        frame, landmark, features, camera_matrix = process_frame(
            cam, detector, camera_matrix
        )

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

        predicted_dot = canvas.create_oval(
            x-r, y-r, x+r, y+r, fill="green"
        )

        dist = ((x - pairs[current][0])**2 + (y - pairs[current][1])**2)**(1/2)
        accuracy = max(0,100* (1- (dist/(height/2))))
        accuracy_scores.append(accuracy)

        #print("Actual:", pairs[current])
        #print("Predicted:", (x, y))
        
        window.after(2000, next_dot)

    def next_dot():
        nonlocal current, dot, sample_count

        canvas.delete(dot)
        canvas.delete(predicted_dot)

        current_prediction.clear()
        sample_count = 0

        current += 1

        if current < len(pairs):
            dot = show_dot(canvas, pairs, current)
            window.after(2000, start_collection)
        else:
            window.destroy()

    def start_collection():
        nonlocal start_time

        start_time = time.monotonic()
        collect_sample()

    #EVAL
    dot = show_dot(canvas, pairs, current)

    window.after(1500, start_collection)

    window.mainloop()

    cam.release()
    detector.close()

    if len(all_predictions) == len(pairs) * 60:
        print("ev complete")
        print(f"validation accuracy: {np.mean(accuracy_scores):.2f}%")
        return np.array(all_predictions), np.array(actual_pos)

    print("ev incomplete")
    return None
