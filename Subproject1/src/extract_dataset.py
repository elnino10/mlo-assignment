from pathlib import Path

import pandas as pd

from hand_landmark_extractor import HandLandmarkExtractor


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "SignAlphaSet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Extraction configuration
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGES_PER_CLASS = 5
MIN_DETECTION_CONFIDENCE = 0.5


def get_dataset_images():
    """Collect a fixed number of images from each letter directory."""
    selected_images = []

    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        selected_images.extend(
            (class_dir.name, image_path)
            for image_path in image_paths[:IMAGES_PER_CLASS]
        )

    return selected_images


def main():
    """Extract hand landmarks from the dataset."""
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Dataset directory verified.")
    print("Output directory ready.")

    ###############################################
    images = get_dataset_images()

    print(f"Selected images: {len(images)}")
    print("First five selections:")

    for label, image_path in images[:5]:
        print(f"Label: {label}, Image: {image_path.name}")
    ################################################

    extractor = HandLandmarkExtractor(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        suppress_warnings=True,
    )

    print("Hand landmark extractor initialised.")

    extractor.close()


if __name__ == "__main__":
    main()