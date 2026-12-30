
import cv2 as cv
import mediapipe as mp
import numpy as np
import time
from landmarks import initialize_detector, get_landmarks
from features import get_camera_matrix, get_features


def bg_track(model):

    predictions = []
    gaze_data = []

    detector = initialize_detector()
    camera_matrix = None
    cam = cv.VideoCapture(0)

    if not cam.isOpened():
        cam.release()
        detector.close()
        return

    start_time = time.monotonic()
    elapsed_time = 0

    while elapsed_time < 10:

        ret, frame = cam.read()
        elapsed_time = time.monotonic() - start_time

        if not ret:
            continue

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

            if len(predictions) > 10:
                    predictions.pop(0)

            x_avg, y_avg = np.mean(predictions, axis=0)
            gaze_data.append([elapsed_time, x_avg,y_avg])
    
    cam.release()
    detector.close()

    return gaze_data
    

