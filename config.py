from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

@dataclass
class PipelineConfig:
    # Model assets
    sam_model_type: str = "vit_l"
    sam_checkpoint: Path = PROJECT_DIR / "models" / "sam_hq_vit_l.pth"
    mediapipe_model: Path = PROJECT_DIR / "models" / "hand_landmarker.task"

    # Image/output settings
    output_root: Path = PROJECT_DIR / "outputs"
    canonical_width: int = 720
    canonical_height: int = 1018
    bg_width_mm: float = 210.0
    bg_height_mm: float = 297.0

    # Existing method parameters
    lama_dilation_kernel: int = 31
    gaussian_kernel: int = 11
    canny_low: int = 50
    canny_high: int = 150
    closing_kernel: int = 3
    closing_iterations: int = 3
    contour_epsilon_ratio: float = 0.08
    minimum_paper_area_ratio: float = 0.30
    max_contours_to_check: int = 5

    # Runtime
    num_hands: int = 1
    save_debug: bool = True
    hand_index: int = 0  # MediaPipe detection order; change if necessary
