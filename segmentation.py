import numpy as np
from seginw.segment_anything import predictor

from adaptive_prompts import generate_adaptive_prompts

def _best_mask(predictor,points,labels):
    points = np.asarray(points, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    masks, scores, _ = predictor.predict(
        point_coords=points,
        point_labels=labels,
        multimask_output=True,
    )
    if len(scores) == 0:
        raise RuntimeError("SAM-HQ predictor returned no masks. Check the input points and labels.")
    best = int(np.argmax(scores))
    return masks[best].astype(bool), float(scores[best])

def segment_hand_and_paper(image_rgb, landmarks, predictor):
    
    height, width = image_rgb.shape[:2]
    prompts = generate_adaptive_prompts(landmarks, width, height)
    required = (
         "paper_input_points" in prompts and
          "paper_input_labels" in prompts and
          "hand_input_points" in prompts and
          "hand_input_labels" in prompts
    )
    if not required:
          raise RuntimeError("Adaptive prompts generation failed. Missing required keys.")
    predictor.set_image(image_rgb)
    paper_mask, paper_score = _best_mask(
          predictor,
          prompts["paper_input_points"],
          prompts["paper_input_labels"]
    )
    hand_mask, hand_score = _best_mask(
          predictor,
          prompts["hand_input_points"],
          prompts["hand_input_labels"]
    )
    if paper_mask.shape != (height, width):
          raise RuntimeError(f"Paper mask shape mismatch: {paper_mask.shape}. Expected ({height}, {width}).")
    if hand_mask.shape != (height, width):
          raise RuntimeError(f"Hand mask shape mismatch: {hand_mask.shape}. Expected ({height}, {width}).")
    return paper_mask, hand_mask, paper_score, hand_score