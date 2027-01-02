import cv2 as cv
import numpy as np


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



def get_eye_position(frame, landmark):

    h, w = frame.shape[:2]

    if landmark is None:
        return None

    right_iris = landmark["right_iris"]
    right_outer = landmark["right_outer"]
    right_inner = landmark["right_inner"]


    left_iris = landmark["left_iris"]
    left_inner = landmark["left_inner"]
    left_outer = landmark["left_outer"]

    try:
        # Horizontal iris positions
        right_posx = (right_iris.x - right_outer.x) / (right_inner.x - right_outer.x)
        left_posx = (left_iris.x - left_inner.x) / (left_outer.x - left_inner.x)

        # Vertical midpoint of eye corners
        right_mid_y = (right_inner.y + right_outer.y) / 2
        left_mid_y = (left_inner.y + left_outer.y) / 2

        # Eye widths in pixels
        right_width = abs(right_inner.x - right_outer.x) * w
        left_width = abs(left_outer.x - left_inner.x) * w

        # Vertical iris positions
        right_posy = ((right_iris.y - right_mid_y) * h) / right_width
        left_posy = ((left_iris.y - left_mid_y) * h) / left_width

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

    print(f"Right: {ear_right:.3f}, Left: {ear_left:.3f}")
    return ear_right> 0.15 and ear_left > 0.15



def get_features(frame, landmark, camera_matrix):
    if not eyes_open(frame,landmark):
        return None

    eye_features = get_eye_position(frame,landmark)

    if eye_features:
        head_pose = get_head_pose(frame,landmark,camera_matrix)
        angles = get_euler_angles(head_pose)

        if angles is None: 
            return None

        #print(eye_features)
        return eye_features #+ list(angles)
        
    else:
        return None