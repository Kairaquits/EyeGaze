import cv2 as cv
import mediapipe as mp
import numpy as np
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

    "nose": face[1],  # to account for head tilts 
    "chin": face[152],
    "mouth_right": face[61],
    "mouth_left": face[291]
    }


dist_coeffs = np.zeros((4,1)) 

pts_3d = np.array([
    (0., 0., 0.),          # Nose
    (0., 330., 65.),       # Chin
    (-225., -170., 135.),  # Right eye
    (225., -170., 135.),   # Left eye
    (-150., 150., 125.),   # Right mouth
    (150., 150., 125.)     # Left mouth
], dtype=np.float64)

def get_camera_matrix(frame):
    h, w = frame.shape[:2]

    focal_length = w
    center = (w / 2, h / 2)

    return np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype=np.float64)


def get_head_pose(frame, landmark, camera_matrix):
    if landmark is None:
        return None

    h, w, c = frame.shape

    names = ["nose", "chin", "right_outer", "left_outer", "mouth_right", "mouth_left"]

    pts_2d = np.array([
        [landmark[name].x * w, landmark[name].y * h]
        for name in names
    ], dtype=np.float64)

    success, rotation, translation = cv.solvePnP(pts_3d, pts_2d, camera_matrix, dist_coeffs)


    return rotation if success else None


def get_euler_angles(rotation):
    matrix, _ = cv.Rodrigues(rotation)

    angles = cv.RQDecomp3x3(matrix)[0]

    pitch, yaw, roll = angles

    if abs(pitch) > 45 or abs(yaw) > 45 or abs(roll) > 45:
        return None

    return yaw, pitch, roll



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


def get_features(frame, landmark, camera_matrix):
    if not eyes_open(frame,landmark):
        return None

    eye_features = get_eye_position(landmark)

    if eye_features:
        head_pose = get_head_pose(frame,landmark,camera_matrix)
        angles = get_euler_angles(head_pose)

        if angles is None: 
            return None

        return eye_features + list(angles)
        
    else:
        return None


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