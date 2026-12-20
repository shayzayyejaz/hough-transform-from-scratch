import cv2
import numpy as np
import os
from myEdgeFilter import myEdgeFilter
from myHoughLines import myHoughLines
from myHoughTransform import myHoughTransform

def myHoughLineSegments(rhoRes, thetaRes, img):
    height, width = img.shape
    diag_len = int(np.ceil(np.sqrt(height**2 + width**2)))
    rhos = np.arange(-diag_len, diag_len + 1, rhoRes)
    thetas = np.arange(0, np.pi, thetaRes)

    cos_thetas = np.cos(thetas)
    sin_thetas = np.sin(thetas)

    accumulator = np.zeros((len(rhos), len(thetas)), dtype=np.uint64)

    y_coords, x_coords = np.nonzero(img)
    for y, x in zip(y_coords, x_coords):
        for theta_idx, (cos_theta, sin_theta) in enumerate(zip(cos_thetas, sin_thetas)):
            rho = x * cos_theta + y * sin_theta
            rho_idx = np.argmin(np.abs(rhos - rho))
            accumulator[rho_idx, theta_idx] += 1

    max_votes = np.max(accumulator)
    high_vote_coords = np.column_stack(np.nonzero(accumulator >= max_votes * 0.5))

    lines = []
    for rho_idx, theta_idx in high_vote_coords:
        rho = rhos[rho_idx]
        theta = thetas[theta_idx]
        cos_theta = cos_thetas[theta_idx]
        sin_theta = sin_thetas[theta_idx]

        x1 = 0
        y1 = int(rho / sin_theta) if np.abs(sin_theta) > 1e-5 else 0
        x2 = int(rho / cos_theta) if np.abs(cos_theta) > 1e-5 else width - 1
        y2 = 0

        lines.append([(x1, y1, x2, y2)])  # Append a tuple instead of a list

    return lines



datadir    = "../data"    # the directory containing the images
resultsdir = "../results"   # the directory for dumping results

# parameters
sigma     = 2
threshold = 0.03
rhoRes    = 2
thetaRes  = np.pi / 90
nLines    = 15
# end of parameters
if not os.path.exists(resultsdir):
    os.makedirs(resultsdir)
for file in os.listdir(datadir):
    if file.endswith('.jpg'):

        file = os.path.splitext(file)[0]
        
        # read in images
        img = cv2.imread('%s/%s.jpg' % (datadir, file))
        
        if (img.ndim == 3):
            img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        
        img = np.float32(img) / 255
        
        # actual Hough line code function calls
        img_edge = myEdgeFilter(img, sigma)
        img_threshold = np.float32(img_edge > threshold)
        [img_hough, rhoScale, thetaScale] = myHoughTransform(img_threshold, \
                                                             rhoRes, thetaRes)
        [rhos, thetas] = myHoughLines(img_hough, nLines)

        lines = cv2.HoughLinesP(np.uint8(255 * img_threshold), rhoRes, thetaRes, \
                                50, minLineLength = 20, maxLineGap = 5)
        # lines = myHoughLineSegments(rhoRes=rhoRes,thetaRes=thetaRes,img=np.uint8(255 * img_threshold))

        # everything below here just saves the outputs to files
        fname = '%s/%s_01edge.png' % (resultsdir, file)
        cv2.imwrite(fname, 255 * np.sqrt(img_edge / img_edge.max()))
        
        fname = '%s/%s_02threshold.png' % (resultsdir, file)
        cv2.imwrite(fname, 255 * img_threshold)
        
        fname = '%s/%s_03hough.png' % (resultsdir, file)
        cv2.imwrite(fname, 255 * img_hough / img_hough.max())
        
        fname = '%s/%s_04lines.png' % (resultsdir, file)
        img_lines = np.dstack([img,img,img])

        # display line results from myHoughLines function in red
        for k in np.arange(nLines):
            a = np.cos(thetaScale[thetas[k]])
            b = np.sin(thetaScale[thetas[k]])
            
            x0 = a*rhoScale[rhos[k]]
            y0 = b*rhoScale[rhos[k]]
            
            x1 = int(x0 + 1000*(-b))
            y1 = int(y0 + 1000*(a))
            
            x2 = int(x0 - 1000*(-b))
            y2 = int(y0 - 1000*(a))
            
            cv2.line(img_lines,(x1,y1),(x2,y2),(0,0,255),1)
        
        # display line segment results from cv2.HoughLinesP in green
        for line in lines:
            coords = line[0]
            cv2.line(img_lines, (coords[0], coords[1]), (coords[2], coords[3]), \
                     (0, 255, 0), 1)

        cv2.imwrite(fname, 255 * img_lines)

