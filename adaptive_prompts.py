import numpy as np
def generate_adaptive_prompts(landmarks, img_width,img_height):
    """
    Generate HandAnthro-style adaptive SAM-HQ prompts.

    Parameters
    ----------
    landmarks:
        21 MediaPipe landmarks in pixel coordinates.
        Shape: (21, 2)

    image_width:
        Original image width.

    image_height:
        Original image height.

    Returns
    -------
    Dictionary containing:
        finger_length
        paper_points
        paper_input_points
        paper_input_labels
        hand_input_points
        hand_input_labels
    """
    landmarks = np.asarray(landmarks, dtype=np.float32)

    m0 = landmarks[0]    # Wrist
    m9 = landmarks[9]    # Middle-finger root
    m12 = landmarks[12]  # Middle-finger tip

    L = np.linalg.norm(m12-m9)
    # Calculate middle-finger length
    L = np.linalg.norm(m12 - m9)

    # Calculate paper prompts
    pTL = m12 + np.array([-L / 1.5, -L / 7])
    pTR = m12 + np.array([ L / 1.5, -L / 7])

    pBL = m0 + np.array([-L / 1.5, L / 10])
    pBR = m0 + np.array([ L / 1.5, L / 10])

    paper_points = np.array(
        [pTL, pTR, pBL, pBR],
        dtype=np.float32
    )

    # Clip coordinates to image boundaries
    paper_points[:, 0] = np.clip(
        paper_points[:, 0], 0, img_width - 1
    )

    paper_points[:, 1] = np.clip(
        paper_points[:, 1], 0, img_height - 1
    )

    # Paper segmentation:
    # Four positive paper points + one negative hand point
    paper_input_points = np.vstack([
        paper_points,
        m9.reshape(1, 2)
    ])

    paper_input_labels = np.array(
        [1, 1, 1, 1, 0],
        dtype=np.int32
    )

    # Hand segmentation:
    # 21 positive hand points + four negative paper points
    hand_input_points = np.vstack([
        landmarks,
        paper_points
    ])

    hand_input_labels = np.array(
        [1] * 21 + [0] * 4,
        dtype=np.int32
    )

    return {
        "finger_length": L,

        "paper_points": paper_points,

        "paper_input_points": paper_input_points,
        "paper_input_labels": paper_input_labels,

        "hand_input_points": hand_input_points,
        "hand_input_labels": hand_input_labels
    }
