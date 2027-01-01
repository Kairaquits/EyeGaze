import ctypes
ctypes.windll.shcore.SetProcessDpiAwareness(2)

from calibration import calibrate
from model import train_model
from tracking import bg_track
from visuals import generate_heatmap


def main():

    result = calibrate()

    if result is None:
        return

    X, y, width, height = result

    model = train_model(X, y)

    print("Starting background tracking")

    gaze_data = bg_track(model)

    if gaze_data is None:
        return

    print("Samples collected:", len(gaze_data))
    generate_heatmap(gaze_data, width, height)

   #print("Tracking done")
   #print(gaze_data)


if __name__ == "__main__":
    main()