
import numpy as np
from scipy.ndimage import maximum_filter

def myHoughLines(img_hough, n_lines):
    # Apply non-maximum suppression to the Hough accumulator
    neighborhood = np.ones((3, 3))
    img_hough_suppressed = img_hough.copy()
    img_hough_suppressed = img_hough_suppressed * (img_hough == maximum_filter(img_hough, footprint=neighborhood, mode='constant'))

    # Find the coordinates of the n_lines strongest peaks
    rhos, thetas = np.unravel_index(np.argsort(-img_hough_suppressed.ravel()), img_hough_suppressed.shape)
    rhos = rhos[:n_lines]
    thetas = thetas[:n_lines]

    return rhos, thetas