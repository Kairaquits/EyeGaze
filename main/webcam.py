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


def draw_iris_pt(frame,result): 

    if not result.face_landmarks:
        print("No face found.")
        return

    face = result.face_landmarks[0]
    iris = [face[468], face[473]]
    h, w, c = frame.shape 

    for i in iris:
        x_coord = int(i.x * w)
        y_coord = int(i.y * h)
        cv.circle(frame, (x_coord, y_coord), 4, (255, 0, 0), -1)

def draw_eye_corner(frame,result): #merge to prev function later
    if not result.face_landmarks:
        print("No face found.")
        return

    face = result.face_landmarks[0]
    corner = [face[33], face[133], face[263],face[362]]
    h, w, c = frame.shape 

    for i in corner:
        x_coord = int(i.x * w)
        y_coord = int(i.y * h)
        cv.circle(frame, (x_coord, y_coord), 1, (0, 0, 255), -1)


    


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

    draw_iris_pt(frame, result)
    draw_eye_corner(frame, result)

    cv.imshow("Webcam",frame)

 

    if cv.waitKey(1) == ord('q'):
        break


    
cam.release()
cv.destroyAllWindows()