import numpy as np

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

        lines.append([(x1, y1, x2, y2)]) 

    return lines
