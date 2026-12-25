import cv2
import numpy as np
from rectification import order_corners


def detect_paper_corners(paper_mask,config):
    """Detect a four-corner paper contour using the thresholds from the test script."""
    mask = np.asarray(paper_mask, dtype=np.uint8)
    if mask.ndim !=2:
        raise ValueError("paper_mask must be a single-channel image.")
    if config.gaussian_kernel < 1 or config.gaussian_kernel % 2 == 0:
        raise ValueError("Gaussian kernel size must be a positive odd integer.")  
    blurred = cv2.GaussianBlur(
        mask, (config.gaussian_kernel, config.gaussian_kernel), 0
        )
    edges = cv2.Canny(blurred, config.canny_low, config.canny_high)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (config.closing_kernel, config.closing_kernel)
    )
    closed = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, kernel, iterations=config.closing_iterations
    )
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    min_area = config.minimum_paper_area_ratio * mask.shape[0] * mask.shape[1]
    diagnostics = []
    for i, contour in enumerate(contours[:config.max_contours_to_check]):
        perimeter = cv2.arcLength(contour,True)
        if perimeter <= 0:
            continue
        approx = cv2.approxPolyDP(
            contour, config.contour_epsilon_ratio * perimeter, True
        )
        area = cv2.contourArea(approx)
        diagnostics.append({
            "contour_index": i + 1,
            "approx_points": len(approx),
            "area": area,
            "perimeter": perimeter
        })
        if len(approx) == 4 and area >= min_area:
            corners = order_corners(approx.reshape(4, 2))
            return corners, edges, closed, diagnostics
    raise RuntimeError(
        "No valid four-corner paper contour found. "
        f"Check the diagnostics for more information: {diagnostics}"
    )
