import cv2 as cv
import sys

from landmarks import initialize_detector, get_landmarks
from features import get_camera_matrix, get_features
from visuals import draw_pts
from camera import initialize_camera, process_frame


def main():

    camera_matrix = None
    detector = initialize_detector()

    cam = initialize_camera()

    if cam is None:
        sys.exit("cant open cam")


    while True:

        frame, landmark, features, camera_matrix = process_frame(cam, detector, camera_matrix)
        
        if frame is None:
            continue 

        draw_pts(frame, landmark)

        frame = cv.flip(frame, 1) 
        cv.imshow("Webcam",frame)
        if cv.waitKey(1) == ord('q'):
            break

 
    cam.release()
    cv.destroyAllWindows()


main()