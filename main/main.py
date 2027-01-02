import ctypes
ctypes.windll.shcore.SetProcessDpiAwareness(2)

from main.calibration import calibrate
from main.model import train_model
from main.tracking import bg_track
from main.visuals import generate_heatmap
from evaluation.live_evaluation import track_gaze
from evaluation.evaluation import evaluate_model

def main():

    result = calibrate()

    if result is None:
        return

    X, y, width, height = result

    model = train_model(X, y)

    print("Starting background tracking")

    #gaze_data = bg_track(model)
    #gaze_data = track_gaze(model)
    gaze_data = evaluate_model(model)

    if gaze_data is None:
        return

    #print("Samples collected:", len(gaze_data))
    #generate_heatmap(gaze_data, width, height)

   #print("Tracking done")
   #print(gaze_data)


if __name__ == "__main__":
    main()