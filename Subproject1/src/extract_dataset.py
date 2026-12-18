from pathlib import Path

import pandas as pd
import cv2

from hand_landmark_extractor import HandLandmarkExtractor

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "data" / "SignAlphaSet"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Extraction configuration
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGES_PER_CLASS = 5
MIN_DETECTION_CONFIDENCE = 0.2


def get_dataset_images():
    """Collect a fixed number of images from each letter directory."""
    selected_images = []

    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        # Collect image paths with valid extensions
        image_paths = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if IMAGES_PER_CLASS is not None:
            image_paths = image_paths[:IMAGES_PER_CLASS]

        # Add the selected images along with their corresponding class labels
        selected_images.extend(
            (class_dir.name, image_path) for image_path in image_paths
        )

    return selected_images


def main():
    """Extract hand landmarks from the dataset."""
    print(f"Dataset directory: {DATASET_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")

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

    landmark_rows = []
    extraction_issues = []

    try:
        for index, (label, image_path) in enumerate(images, start=1):
            print(f"Processing {index}/{len(images)}: {image_path.name}")

            image = cv2.imread(str(image_path))

            if image is None:
                extraction_issues.append(
                    {
                        "label": label,
                        "image_filename": image_path.name,
                        "image_path": image_path.relative_to(DATASET_DIR).as_posix(),
                        "issue": "Image could not be read",
                        "detected_hands": 0,
                    }
                )
                continue

            try:
                hands = extractor.process_image_landmarks(image)

                if len(hands) == 0:
                    issue = "No hand detected"

                elif len(hands) > 1:
                    issue = "Multiple hands detected"

                else:
                    hand_df = extractor.hands_data_to_dataframe(hands)

                    row = hand_df.iloc[0].to_dict()
                    row["label"] = label
                    row["image_filename"] = image_path.name
                    row["image_path"] = image_path.relative_to(DATASET_DIR).as_posix()

                    landmark_rows.append(row)
                    continue

                extraction_issues.append(
                    {
                        "label": label,
                        "image_filename": image_path.name,
                        "image_path": image_path.relative_to(DATASET_DIR).as_posix(),
                        "issue": issue,
                        "detected_hands": len(hands),
                    }
                )

            except Exception as error:
                extraction_issues.append(
                    {
                        "label": label,
                        "image_filename": image_path.name,
                        "image_path": image_path.relative_to(DATASET_DIR).as_posix(),
                        "issue": str(error),
                        "detected_hands": -1,
                    }
                )

    finally:
        extractor.close()

    # Convert collected records into DataFrames
    features_df = pd.DataFrame(landmark_rows)
    issues_df = pd.DataFrame(extraction_issues)

    class_summary = []

    for label in sorted({label for label, _ in images}):
        selected_count = sum(1 for image_label, _ in images if image_label == label)

        successful_count = (
            int((features_df["label"] == label).sum()) if not features_df.empty else 0
        )

        issue_count = (
            int((issues_df["label"] == label).sum()) if not issues_df.empty else 0
        )

        class_summary.append(
            {
                "label": label,
                "selected": selected_count,
                "successful": successful_count,
                "issues": issue_count,
            }
        )

    class_summary_df = pd.DataFrame(class_summary)

    # Save the sample extraction results
    features_df.to_csv(
        OUTPUT_DIR / "landmark_features_sample.csv",
        index=False,
    )

    issues_df.to_csv(
        OUTPUT_DIR / "extraction_issues_sample.csv",
        index=False,
    )

    print("\nExtraction summary")
    print("------------------")
    print(f"Images selected: {len(images)}")
    print(f"Successful extractions: {len(features_df)}")
    print(f"Extraction issues: {len(issues_df)}")
    print(f"Feature dataset shape: {features_df.shape}")

    print("\nPer-class extraction summary:")
    print(class_summary_df.to_string(index=False))

    if not issues_df.empty:
        print("\nIssue breakdown:")
        print(issues_df["issue"].value_counts())

    print(f"\nResults saved to: {OUTPUT_DIR}")

    class_summary_df.to_csv(
        OUTPUT_DIR / "class_extraction_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
