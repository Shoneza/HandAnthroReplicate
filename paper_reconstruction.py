import cv2
import numpy as np


def prepare_lama_inputs(paper_mask, hand_mask, kernel_size=31):
    """
    Prepare LaMa inputs. White pixels in lama_mask identify the region to inpaint.
    The paper mask is converted to a three-channel RGB image, matching the
    original experimental implementation.
    """
    paper_mask = np.asarray(paper_mask).astype(bool)
    hand_mask = np.asarray(hand_mask).astype(bool)

    print(f"paper_mask shape: {paper_mask.shape}, hand_mask shape: {hand_mask.shape}")
    print(hand_mask)
    if paper_mask.shape != hand_mask.shape:
        raise ValueError("Paper and hand masks size mismatch.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer.")

    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    hand_dilated = cv2.dilate(hand_mask.astype(np.uint8), kernel, iterations=1)
    paper_gray = paper_mask.astype(np.uint8) * 255
    paper_rgb = cv2.cvtColor(paper_gray, cv2.COLOR_GRAY2RGB)
    lama_mask = hand_dilated * 255
    return paper_rgb, lama_mask


def reconstruct_paper(paper_mask, hand_mask, lama, kernel_size=31):
    """Run LaMa and return a binary reconstructed paper mask."""
    paper_rgb, lama_mask = prepare_lama_inputs(
        paper_mask, hand_mask, kernel_size=kernel_size
    )
    reconstructed = lama(paper_rgb, lama_mask)
    reconstructed_np = np.asarray(reconstructed)
    if reconstructed_np.ndim == 3:
        if reconstructed_np.shape[2] == 4:
            reconstructed_np = reconstructed_np[:, :, :3]
        gray = cv2.cvtColor(reconstructed_np.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = reconstructed_np.astype(np.uint8)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    return binary, paper_rgb, lama_mask
