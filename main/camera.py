import cv2 as cv
import mediapipe as mp
import time

from main.landmarks import get_landmarks
from main.features import get_camera_matrix, get_features



def initialize_camera():

    cam = cv.VideoCapture(0)

    if not cam.isOpened():
        cam.release()
        return None

    cam.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv.CAP_PROP_FRAME_HEIGHT, 720)

    return cam



def process_frame(cam, detector, camera_matrix):

    ret, frame = cam.read()

    if not ret:
        return None, None, None, camera_matrix

    
    if camera_matrix is None: 
        camera_matrix = get_camera_matrix(frame)
        
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

    mp_image= mp.Image( 
        image_format=mp.ImageFormat.SRGB,
        data = rgb_frame
    )

    timestamp_ms = int(time.monotonic() * 1000)
    result = detector.detect_for_video(mp_image, timestamp_ms)

    landmark = get_landmarks(result)

    features = get_features(frame, landmark, camera_matrix)

    return frame, landmark, features, camera_matrix
 







