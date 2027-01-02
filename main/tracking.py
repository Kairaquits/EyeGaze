import numpy as np
import time
from main.landmarks import initialize_detector
from main.camera import initialize_camera, process_frame

def bg_track(model):

    predictions = []
    gaze_data = []
    camera_matrix = None

    detector = initialize_detector()
    cam = initialize_camera()

    if cam is None:
        detector.close()
        return None

    start_time = time.monotonic()
    elapsed_time = 0

    while elapsed_time < 15:
        
        frame, landmark, features, camera_matrix = process_frame(cam, detector, camera_matrix)
        elapsed_time = time.monotonic() - start_time
        
        if frame is None:
            continue 

        if features is not None:
            x,y = model.predict([features])[0]
            print(f"Predicted X: {x:.0f}, Y: {y:.0f}")
            predictions.append([x,y])

            if len(predictions) > 10:
                    predictions.pop(0)

            x_avg, y_avg = np.mean(predictions, axis=0)
            gaze_data.append([elapsed_time, x_avg,y_avg])
    
    cam.release()
    detector.close()

    return gaze_data
    

