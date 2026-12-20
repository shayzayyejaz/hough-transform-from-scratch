import numpy as np


def myHoughTransform(img_threshold, rhoRes, thetaRes):
  """
  Applies the Hough Transform to an edge magnitude image.

  Args:
      img_threshold: The edge magnitude image, thresholded for edges.
      rhoRes: The distance resolution of the Hough accumulator (pixels).
      thetaRes: The angular resolution of the Hough accumulator (radians).

  Returns:
      img_hough: The Hough transform accumulator.
      rhoScale: The array of rho values.
      thetaScale: The array of theta values.
  """

  # Get image dimensions
  height, width = img_threshold.shape

  # Define maximum rho based on image diagonal
  max_rho = int(np.sqrt(height**2 + width**2))

  # Define number of bins for rho and theta
  num_rho = int(max_rho / rhoRes) + 1
  num_theta = int(2 * np.pi / thetaRes)

  # Initialize accumulator and scales
  img_hough = np.zeros((num_rho, num_theta))
  rhoScale = np.linspace(0, max_rho, num_rho)
  thetaScale = np.linspace(0, 2 * np.pi, num_theta)

  # Perform voting for each edge pixel
  for y in range(height):
    for x in range(width):
      if img_threshold[y, x] > 0:
        for theta in range(num_theta):
          # Calculate rho based on parameterization
          rho = x * np.cos(thetaScale[theta]) + y * np.sin(thetaScale[theta])
          # Ensure rho is positive
          if rho > 0:
            # Cast rho to integer index for accumulator
            rho_index = int(rho / rhoRes)
            img_hough[rho_index, theta] += 1

  return img_hough, rhoScale, thetaScale


