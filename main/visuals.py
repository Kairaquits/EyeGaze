import cv2 as cv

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
