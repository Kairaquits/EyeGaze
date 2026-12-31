import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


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

def generate_heatmap(gaze_data,width,height):

    if len(gaze_data) == 0:
        return
    
    gaze_array = np.array(gaze_data)

    x = gaze_array[:,1]
    y = gaze_array[:,2]

    H, xedges, yedges = np.histogram2d(x,y, bins = (32,18), range=[[0, width], [0, height]])

    H_smooth = gaussian_filter(H, 1.0)

    plt.imshow(H_smooth.T, cmap="jet", extent=[0, width, height, 0], interpolation="bilinear", alpha = 0.5)

    plt.get_current_fig_manager().full_screen_toggle()

    plt.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

    plt.show()

