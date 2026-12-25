import cv2 as cv
import sys


cam = cv.VideoCapture(0)

if not cam.isOpened():
    sys.exit("Cannot open cam")

while True:


    ret, frame = cam.read()

    if not ret:
        sys.exit("frame capture unsuccessful")
        break

    cv.imshow("Webcam",frame)

    if cv.waitKey(1) == ord('q'):
        break

    
cam.release()
cv.destroyAllWindows()