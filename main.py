import argparse
from pathlib import Path

from config import PipelineConfig
from models import load_models, close_models
from pipeline import process_image

def main():
    parser = argparse.ArgumentParser(
        description="Run the complete preprocessing pipeline for one image."
    )
    parser.add_argument("image", help="Path to the input hand-on-paper image")
    parser.add_argument("--output", default=None, help="Optional output directory")
    parser.add_argument("--hand-index", type=int, default=0,
                        help="MediaPipe detection index of the hand to process")
    parser.add_argument("--no-debug", action="store_true",
                        help="Save only final image and metadata")
    args = parser.parse_args()

    config = PipelineConfig(
        hand_index=args.hand_index,
        save_debug=not args.no_debug
    )
    models = load_models(config)
    try:
        result = process_image(args.image, models, config, args.output)
        print(f"Pipeline completed. Final image saved at: {result.final_image}")
        print(f"Output: {Path(args.output) if args.output else config.output_root / Path(args.image).stem}")
        print(f"Final image shape: {result.final_image.shape}")
        print(f"Paper corners: {result.paper_corners.tolist()}")
    finally:
        close_models(models)
if __name__ == "__main__":
    main()