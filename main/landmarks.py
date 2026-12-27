import mediapipe as mp

model_path = "../models/face_landmarker.task"

def initialize_detector():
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

    return detector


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


