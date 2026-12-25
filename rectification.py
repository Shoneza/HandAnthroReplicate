import cv2
import numpy as np

def order_corners(points):
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2):
        raise ValueError(
            f"Expected 4 points with shape (4, 2), got {points.shape}."
        )
    

    # Sum of x and y coordinates
    sums = points.sum(axis=1)

    # Difference between y and x coordinates
    differences = points[:, 1] - points[:, 0]


    ordered = np.array([
        points[np.argmin(sums)],         # TL
        points[np.argmin(differences)],  # TR
        points[np.argmax(sums)],         # BR
        points[np.argmax(differences)]   # BL
    ], dtype=np.float32)

    if len(np.unique(ordered, axis=0)) != 4:
        raise ValueError(
            "Corner ordering failed. Inspect the detected quadrilateral."
        )
    if not cv2.isContourConvex(ordered.astype(np.int32)):
        raise ValueError(
            "Detected quadrilateral is not convex. Check the input points."
        )

    return ordered

def calculate_destination_size(corners, bg_width_mm=210, bg_height_mm=297):
    tl,tr,br,bl = np.asarray(corners, dtype=np.float32)
    # Estimate width from the longer opposing side
    top_width = np.linalg.norm(tr - tl)
    bottom_width = np.linalg.norm(br - bl)
    init_width = max(top_width, bottom_width)
    # Estimate height from the longer opposing side
    left_height = np.linalg.norm(bl - tl)
    right_height = np.linalg.norm(br - tr)
    init_height = max(left_height, right_height)

    ratio = bg_width_mm / bg_height_mm

    adjusted_height = init_width / ratio
    adjustment_a = abs(adjusted_height - init_height)

    adjusted_width = init_height * ratio
    adjustment_b = abs(adjusted_width - init_width)

    if adjustment_a < adjustment_b:
        final_width = int(round(init_width))
        final_height = int(round(adjusted_height))
    else:
        final_width = int(round(adjusted_width))
        final_height = int(round(init_height))
    return int(round(final_width)), int(round(final_height))
def rectify_hand(image_rgb, hand_mask, corners, config):
    """Apply one homography to the original image and original (undilated) hand mask."""
    width, height = calculate_destination_size(
        corners, config.bg_width_mm, config.bg_height_mm
    )
    destination = np.array([
        [0,0],[width-1,0],
        [width-1,height-1],[0,height-1]
    ], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(
        np.asarray(corners, dtype=np.float32), destination
    )
    warped_image = cv2.warpPerspective(
        image_rgb, homography, (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255,255,255)
    )
    hand_u8 = np.asarray(hand_mask).astype(np.uint8) * 255
    warped_hand_mask = cv2.warpPerspective(
        hand_u8, homography, (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    final_image = cv2.resize(
        warped_image, (config.canonical_width, config.canonical_height),
        interpolation=cv2.INTER_LINEAR
    )

    final_mask = cv2.resize(
        warped_hand_mask, (config.canonical_width, config.canonical_height),
        interpolation=cv2.INTER_NEAREST
    )
    return final_image, final_mask, homography,( width, height)