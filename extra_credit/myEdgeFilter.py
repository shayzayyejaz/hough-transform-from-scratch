import numpy as np
from scipy.signal import gaussian
from math import pi
from myImageFilter import myImageFilter

def myEdgeFilter(img0, sigma):
    # Smooth the image using a Gaussian filter
    hsize = int(2 * np.ceil(3 * sigma) + 1)

    gauss_kernel_1d = gaussian(hsize, sigma)
    gauss_kernel_2d = np.outer(gauss_kernel_1d, gauss_kernel_1d)

    smoothed_img = myImageFilter(img0, gauss_kernel_2d)

    # Calculate image gradients using Sobel filters
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    sobel_y = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]])
    imgx = myImageFilter(smoothed_img, sobel_x)
    imgy = myImageFilter(smoothed_img, sobel_y)

    # Compute gradient magnitude and angle
    img1 = np.sqrt(imgx**2 + imgy**2)
    theta = np.arctan2(imgy, imgx)

    # Non-maximum suppression
    rows, cols = img0.shape
    img1_suppressed = np.zeros_like(img1)
    for i in range(1, rows - 1):
        for j in range(1, cols - 1):
            angle = theta[i, j] * 180 / pi
            if (0 <= angle < 22.5) or (157.5 <= angle <= 180):
                prev_pixel = img1[i, j - 1]
                next_pixel = img1[i, j + 1]
            elif (22.5 <= angle < 67.5):
                prev_pixel = img1[i - 1, j + 1]
                next_pixel = img1[i + 1, j - 1]
            elif (67.5 <= angle < 112.5):
                prev_pixel = img1[i - 1, j]
                next_pixel = img1[i + 1, j]
            else:
                prev_pixel = img1[i + 1, j + 1]
                next_pixel = img1[i - 1, j - 1]

            if img1[i, j] >= prev_pixel and img1[i, j] >= next_pixel:
                img1_suppressed[i, j] = img1[i, j]
                
    mask = img1_suppressed < 1.7
    img1_suppressed[mask] = 0            
    return img1_suppressed
