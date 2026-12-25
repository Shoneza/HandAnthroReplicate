import mediapipe as mp
import numpy as np
def detect_hand(image_rgb, landmarker, hand_index=0):
    """Return the selected hand's 21 landmarks in original-image pixel coordinates."""
    height, width, _ = image_rgb.shape
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(image_rgb)
    )
    results = landmarker.detect(mp_image)

    if not results.hand_landmarks:
        raise RuntimeError("No hands detected in the image.")
    if hand_index >= len(results.hand_landmarks) or hand_index < 0:
        raise RuntimeError(f"Invalid hand_index {hand_index}. Detected hands: {len(results.hand_landmarks)}")
    print(f"Results: {results}")
    selected = results.hand_landmarks[0]
    print(f"Selected hand landmarks: {selected}")
    landmarks = np.array([[lm.x * width, lm.y * height] for lm in selected], dtype=np.float32)
    if landmarks.shape != (21, 2):
        raise RuntimeError(f"Unexpected landmarks shape: {landmarks.shape}. Expected (21, 2).")
    return landmarks, results