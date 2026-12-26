import cv2 as cv
import mediapipe as mp
import time
import sys

model_path = "../models/face_landmarker.task"


BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

detector = FaceLandmarker.create_from_options(options)


def get_landmarks(result):
    if not result.face_landmarks:
        print("No face found.")
        return None

    face = result.face_landmarks[0]
    
    return {
    "right_iris": face[468],
    "right_outer": face[33],
    "right_inner": face[133],
    "right_upper": face[159],
    "right_lower": face[145],

    "left_iris": face[473],
    "left_inner":face[362],
    "left_outer": face[263],
    "left_upper": face[386],
    "left_lower" :face[374],

    "nose": face[1],
    "chin": face[152],
    "mouth_right": face[61],
    "mout_left": face[291]
    }

def draw_pts(frame, landmark):
    if landmark is None:
        return None

    h, w, c = frame.shape

    for name, i in landmark.items():
        if "iris" in name:
            radius = 4
            colour = (255, 0, 0)

        elif "inner" in name or "outer" in name:
            radius = 1
            colour = (0, 0, 255)

        else:
            continue

        x_coord = int(i.x * w)
        y_coord = int(i.y * h)

        cv.circle(frame, (x_coord, y_coord), radius, colour, -1)


def get_eye_position(landmark):

    if landmark is None:
        return None

    right_iris = landmark["right_iris"]
    right_outer = landmark["right_outer"]
    right_inner = landmark["right_inner"]
    right_upper = landmark["right_upper"]
    right_lower = landmark["right_lower"]
    left_iris = landmark["left_iris"]
    left_inner = landmark["left_inner"]
    left_outer = landmark["left_outer"]
    left_upper = landmark["left_upper"]
    left_lower = landmark["left_lower"]

    try:
        # Horizontal iris positions
        right_posx = (right_iris.x - right_outer.x) / (right_inner.x - right_outer.x)
        left_posx = (left_iris.x - left_inner.x) / (left_outer.x - left_inner.x)

        # Vertical iris positions
        right_posy = (right_iris.y - right_upper.y) / (right_lower.y - right_upper.y)
        left_posy = (left_iris.y - left_upper.y) / (left_lower.y - left_upper.y)

    except ZeroDivisionError:
        return None

    return [right_posx, left_posx, right_posy, left_posy]

def eyes_open(frame,landmark):
    if landmark is None:
        return False 

    h,w,c = frame.shape

    right_outer = landmark["right_outer"]
    right_inner = landmark["right_inner"]
    right_upper = landmark["right_upper"]
    right_lower = landmark["right_lower"]
    left_inner = landmark["left_inner"]
    left_outer = landmark["left_outer"]
    left_upper = landmark["left_upper"]
    left_lower = landmark["left_lower"]

    try:
        # eye aspect ratio
        ear_right = (abs(right_lower.y - right_upper.y) * h) / (abs(right_inner.x - right_outer.x) * w)
        ear_left = (abs(left_lower.y - left_upper.y) * h) / (abs(left_inner.x - left_outer.x) * w)
    except ZeroDivisionError:
        return False

    return ear_right> 0.2 and ear_left > 0.2


    

def main():

    cam = cv.VideoCapture(0)

    if not cam.isOpened():
        sys.exit("Cannot open cam")

    while True:

        ret, frame = cam.read()

        if not ret:
            print("frame capture unsuccessful")
            break

        frame = cv.flip(frame, 1) # for display
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB) # for mediapipe detection

        mp_image= mp.Image( 
            image_format=mp.ImageFormat.SRGB,
            data = rgb_frame
        )

        timestamp_ms = int(time.monotonic() * 1000)

        result = detector.detect_for_video(mp_image, timestamp_ms)

        landmark = get_landmarks(result)

        draw_pts(frame, landmark)

        if eyes_open(frame, landmark): # only calculate when eyes are open
            features = get_eye_position(landmark) # eye positions
            if features:
                print(features)
        else:
            print("Eyes closed or invalid landmarks")


        cv.imshow("Webcam",frame)
        if cv.waitKey(1) == ord('q'):
            break

 
    cam.release()
    cv.destroyAllWindows()


main()