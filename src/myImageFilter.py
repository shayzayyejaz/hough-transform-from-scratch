import numpy as np

def myImageFilter(img0, h):
    # Get the dimensions of the image and the filter
    img_rows, img_cols = img0.shape
    filter_rows, filter_cols = h.shape

    # Pad the image with the nearest pixel values
    padded_img = np.pad(img0, ((filter_rows // 2, filter_rows // 2), (filter_cols // 2, filter_cols // 2)), mode='edge')

    # Initialize the output image with zeros
    img1 = np.zeros_like(img0)

    # Perform convolution
    for i in range(img_rows):
        for j in range(img_cols):
            img1[i, j] = np.sum(padded_img[i:i + filter_rows, j:j + filter_cols] * h)

    return img1