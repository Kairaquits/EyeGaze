import cv2 as cv
import sys

img = cv.imread("parrot.jpg")

if img is None:
    sys.exit("img not found")

print(img.shape)

print(img[0,0])
print(img[300, 50])
img[0:100, 0:100] = [0, 0, 255]

cv.imshow("Display window", img)
k = cv.waitKey(0)
cv.destroyAllWindows()

