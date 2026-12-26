from pathlib import Path
import torch
import mediapipe as mp
from segment_anything_hq import SamPredictor, sam_model_registry
from simple_lama_inpainting import SimpleLama

def load_models(config):
    """Load expensive models once and reuse them for multiple images."""
    if not Path(config.sam_checkpoint).exists():
        raise FileNotFoundError(f"SAM-HQ checkpoint not found at {config.sam_checkpoint}.")
    if not Path(config.mediapipe_model).exists():
        raise FileNotFoundError(f"MediaPipe model not found at {config.mediapipe_model}.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.mediapipe_model)),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=config.num_hands
    )
    landmarker = HandLandmarker.create_from_options(options)
    sam = sam_model_registry[
        config.sam_model_type](
            checkpoint=str(config.sam_checkpoint)
            )
    sam.to(device=device)
    predictor = SamPredictor(sam)

    lama = SimpleLama()

    return {
        "device": device,
        "landmarker": landmarker,
        "sam_model": sam,
        "sam_predictor": predictor,
        "lama": lama
    }

def close_models(models):
    """Release MediaPipe resources. PyTorch models are released by Python."""
    landmarker = models.get("landmarker")
    if landmarker is not None:
        landmarker.close()
