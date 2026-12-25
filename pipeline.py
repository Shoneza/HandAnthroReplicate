from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np

from hand_detection import detect_hand
from segmentation import segment_hand_and_paper
from paper_reconstruction import reconstruct_paper
from paper_detection import detect_paper_corners
from rectification import rectify_hand
from postprocessing import whiten_background
from utils import read_rgb, save_rgb, save_mask, save_json


@dataclass
class PipelineResult:
    final_image: np.ndarray
    landmarks: np.ndarray
    paper_mask: np.ndarray
    hand_mask: np.ndarray
    completed_paper_mask: np.ndarray
    paper_corners: np.ndarray
    rectified_hand_mask: np.ndarray
    metadata: dict

def process_image(image_path, models, config,output_dir=None):
    """Run the complete preprocessing pipeline for one image."""
    started = time.perf_counter()
    image_path = Path(image_path)
    image_rgb = read_rgb(image_path)
    out = Path(output_dir) if output_dir else config.output_root / image_path.stem
    out.mkdir(parents=True, exist_ok=True)

    landmarks, mp_results = detect_hand(
        image_rgb, models["landmarker"], hand_index=config.hand_index
    )
    paper_mask, hand_mask, paper_score, hand_score = segment_hand_and_paper(
        image_rgb, landmarks, models["sam_predictor"]
    )
    print(f"Paper mask shape: {paper_mask.shape}, Hand mask shape: {hand_mask.shape}")
    completed, lama_rgb, lama_mask = reconstruct_paper(
        paper_mask, hand_mask, models["lama"],
        kernel_size=config.lama_dilation_kernel
    )
    corners, edges, closed_edges, contour_diagnostics = detect_paper_corners(
        completed, config
    )
    rectified, rectified_mask, homography, pre_resize_size = rectify_hand(
        image_rgb, hand_mask, corners, config
    )
    final_image = whiten_background(rectified, rectified_mask)

    scale_x = config.bg_width_mm / config.canonical_width
    scale_y = config.bg_height_mm / config.canonical_height
    metadata = {
        "input_image": str(image_path.resolve()),
        "selected_hand_index": config.hand_index,
        "detected_hand_count": len(mp_results.hand_landmarks or []),
        "paper_segmentation_score": paper_score,
        "hand_segmentation_score": hand_score,
        "paper_corners_original_pixels": corners.tolist(),
        "rectification_size_before_canonical_resize": list(pre_resize_size),
        "canonical_size_pixels": [config.canonical_width, config.canonical_height],
        "bg_size_mm": [config.bg_width_mm, config.bg_height_mm],
        "canonical_scale_mm_per_pixel": {"x": scale_x, "y": scale_y},
        "canonical_scale_pixels_per_mm": {"x": 1 / scale_x, "y": 1 / scale_y},
        "contour_candidates": contour_diagnostics,
        "processing_seconds": round(time.perf_counter() - started, 3),
        "note": (
            "The x/y scales are calculated independently from the configured "
            "canonical dimensions. Verify calibration experimentally before "
            "using them for reported anthropometric measurements."
        ),
    }

    save_rgb(out / "hand_processed.png", final_image)
    save_json(out / "metadata.json", metadata)

    if config.save_debug:
        save_rgb(out / "01_original.png", image_rgb)
        save_mask(out / "02_paper_mask.png", paper_mask)
        save_mask(out / "03_hand_mask.png", hand_mask)
        save_rgb(out / "04_lama_input.png", lama_rgb)
        save_mask(out / "05_lama_inpaint_mask.png", lama_mask)
        save_mask(out / "06_paper_completed.png", completed)
        save_mask(out / "07_paper_edges.png", edges)
        save_mask(out / "08_paper_closed_edges.png", closed_edges)
        save_rgb(out / "09_rectified.png", rectified)
        save_mask(out / "10_hand_mask_rectified.png", rectified_mask)

        overlay = image_rgb.copy()
        pts = np.round(landmarks).astype(int)
        import cv2
        for x, y in pts:
            cv2.circle(overlay, (int(x), int(y)), 4, (0, 255, 0), -1)
        for x, y in np.round(corners).astype(int):
            cv2.circle(overlay, (int(x), int(y)), 8, (255, 0, 0), -1)
        save_rgb(out / "11_landmarks_and_paper_corners.png", overlay)

    return PipelineResult(
        final_image=final_image,
        landmarks=landmarks,
        paper_mask=paper_mask,
        hand_mask=hand_mask,
        completed_paper_mask=completed,
        paper_corners=corners,
        rectified_hand_mask=rectified_mask,
        metadata=metadata
    )