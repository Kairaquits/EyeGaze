import cv2 as cv
import mediapipe as mp
import time
import sys

from landmarks import initialize_detector, get_landmarks
from features import get_camera_matrix, get_features
from visuals import draw_pts


def main():

    camera_matrix = None

    cam = cv.VideoCapture(0)

    if not cam.isOpened():
        sys.exit("Cannot open cam")

    while True:

        ret, frame = cam.read()


        if not ret:
            print("frame capture unsuccessful")
            break

        if camera_matrix is None: camera_matrix = get_camera_matrix(frame)

        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB) # for mediapipe detection

        mp_image= mp.Image( 
            image_format=mp.ImageFormat.SRGB,
            data = rgb_frame
        )

        timestamp_ms = int(time.monotonic() * 1000)
        detector = initialize_detector()
        result = detector.detect_for_video(mp_image, timestamp_ms)

        landmark = get_landmarks(result)
        draw_pts(frame, landmark)
        
        features = get_features(frame, landmark, camera_matrix)

        if features is not None:
            print(features)
        else:
            print("Invalid features")

        # display 
        frame = cv.flip(frame, 1) 
        cv.imshow("Webcam",frame)
        if cv.waitKey(1) == ord('q'):
            break

 
    cam.release()
    cv.destroyAllWindows()


main()