import numpy as np

def whiten_background(rectified_image, rectified_hand_mask, threshold=100):
    """Set pixels outside the hand mask to white, retaining original hand pixels."""
    if rectified_image.shape[:2] != rectified_hand_mask.shape:
        raise ValueError("Image and hand mask size mismatch.")
    return np.where(
        (rectified_hand_mask < threshold)[...,np.newaxis],
        255,
        rectified_image
    ).astype(np.uint8)