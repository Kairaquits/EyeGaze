from calibration import calibrate
from model import train_model
from tracking import bg_track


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

    print("Tracking done")
    print("Samples collected:", len(gaze_data))
    print(gaze_data)


if __name__ == "__main__":
    main()