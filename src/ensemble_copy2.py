from typing import Dict, List, Tuple

import cv2
import layoutparser as lp
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from layout_models import (
    PUBLAYNET_FASTER_RCNN,
    PUBLAYNET_MASK_RCNN,
    ensure_config,
    weights_config,
)


class DocumentLayoutExtractor:
    """
    Extract document layouts using ensemble of Mask R-CNN and Faster R-CNN models.
    Handles overlaps using IoU-based merging.
    """

    def __init__(self, score_threshold: float = 0.2, nms_threshold: float = 0.1):
        """
        Initialize the layout extractor with ensemble models.

        Args:
            score_threshold: ROI_HEADS_SCORE_THRESH_TEST
            nms_threshold: ROI_HEADS_NMS_THRESH_TEST
        """
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold

        # Initialize Mask R-CNN model
        print("Loading Mask R-CNN R50-FPN-3x model...")
        self.mask_rcnn = lp.Detectron2LayoutModel(
            ensure_config(PUBLAYNET_MASK_RCNN),
            extra_config=[
                *weights_config(PUBLAYNET_MASK_RCNN),
                "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
                score_threshold,
                "MODEL.ROI_HEADS.NMS_THRESH_TEST",
                nms_threshold,
            ],
            label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
        )

        # Initialize Faster R-CNN model
        print("Loading Faster R-CNN R50-FPN-3x model...")
        self.faster_rcnn = lp.Detectron2LayoutModel(
            ensure_config(PUBLAYNET_FASTER_RCNN),
            extra_config=[
                *weights_config(PUBLAYNET_FASTER_RCNN),
                "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
                score_threshold,
                "MODEL.ROI_HEADS.NMS_THRESH_TEST",
                nms_threshold,
            ],
            label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
        )

        # Color map for visualization
        self.color_map = {
            "Text": "blue",
            "Title": "red",
            "List": "green",
            "Table": "purple",
            "Figure": "orange",
            "Logo": "cyan",
        }

    def calculate_iou(
        self,
        box1: Tuple[float, float, float, float],
        box2: Tuple[float, float, float, float],
    ) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.

        Args:
            box1, box2: Bounding boxes as (x1, y1, x2, y2)

        Returns:
            IoU score
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        # Calculate intersection area
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i < x1_i or y2_i < y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)

        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def merge_overlapping_boxes(
        self, layouts: List[lp.Layout], iou_threshold: float = 0.3
    ) -> lp.Layout:
        """
        Merge overlapping detections from different models using IoU-based merging.

        Args:
            layouts: List of layout detections from different models
            iou_threshold: IoU threshold for merging

        Returns:
            Merged layout
        """
        if not layouts:
            return lp.Layout()

        # Combine all detections
        all_blocks = []
        for layout in layouts:
            all_blocks.extend(layout)

        if not all_blocks:
            return lp.Layout()

        # Assign default scores if missing
        for block in all_blocks:
            if not hasattr(block, "score") or block.score is None:
                block.score = 0.5

        # Sort by score (descending)
        all_blocks.sort(key=lambda x: x.score, reverse=True)

        merged_blocks = []
        used = [False] * len(all_blocks)

        for i, block1 in enumerate(all_blocks):
            if used[i]:
                continue

            # Find all overlapping blocks
            overlapping = [i]
            box1 = (
                block1.coordinates[0],
                block1.coordinates[1],
                block1.coordinates[2],
                block1.coordinates[3],
            )

            for j, block2 in enumerate(all_blocks[i + 1 :], start=i + 1):
                if used[j]:
                    continue

                box2 = (
                    block2.coordinates[0],
                    block2.coordinates[1],
                    block2.coordinates[2],
                    block2.coordinates[3],
                )

                iou = self.calculate_iou(box1, box2)

                if iou > iou_threshold and block1.type == block2.type:
                    overlapping.append(j)

            # Merge overlapping boxes (weighted average by score)
            if len(overlapping) > 1:
                total_score = sum(all_blocks[idx].score for idx in overlapping)

                x1 = (
                    sum(
                        all_blocks[idx].coordinates[0] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )
                y1 = (
                    sum(
                        all_blocks[idx].coordinates[1] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )
                x2 = (
                    sum(
                        all_blocks[idx].coordinates[2] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )
                y2 = (
                    sum(
                        all_blocks[idx].coordinates[3] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )

                avg_score = total_score / len(overlapping)

                merged_block = lp.TextBlock(
                    block=lp.Rectangle(x1, y1, x2, y2),
                    type=block1.type,
                    score=avg_score,
                )
            else:
                merged_block = block1

            merged_blocks.append(merged_block)
            for idx in overlapping:
                used[idx] = True

        return lp.Layout(merged_blocks)

    def extract_layout(
        self,
        image_path: str,
        use_ensemble: bool = True,
        merge_iou_threshold: float = 0.3,
    ) -> Tuple[np.ndarray, lp.Layout]:
        """
        Extract layout from document image.

        Args:
            image_path: Path to document image
            use_ensemble: Whether to use ensemble of models
            merge_iou_threshold: IoU threshold for merging overlaps

        Returns:
            Tuple of (image, layout)
        """
        # Read image using OpenCV
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        print(f"Image shape: {image_rgb.shape}")

        if use_ensemble:
            print("Running ensemble detection...")
            # Detect with both models
            layout_mask = self.mask_rcnn.detect(image_rgb)
            layout_faster = self.faster_rcnn.detect(image_rgb)

            print(f"Mask R-CNN detections: {len(layout_mask)}")
            print(f"Faster R-CNN detections: {len(layout_faster)}")

            # Merge overlapping detections
            layout = self.merge_overlapping_boxes(
                [layout_mask, layout_faster], iou_threshold=merge_iou_threshold
            )
            print(f"Merged detections: {len(layout)}")
        else:
            # Use only Mask R-CNN
            layout = self.mask_rcnn.detect(image_rgb)
            print(f"Single model detections: {len(layout)}")

        return image_rgb, layout

    def visualize_layout(
        self,
        image: np.ndarray,
        layout: lp.Layout,
        figsize: Tuple[int, int] = (15, 10),
        show_scores: bool = True,
    ):
        """
        Visualize detected layout with bounding boxes using matplotlib.

        Args:
            image: Document image
            layout: Detected layout
            figsize: Figure size
            show_scores: Whether to show confidence scores
        """
        fig, ax = plt.subplots(1, figsize=figsize)
        ax.imshow(image)

        # Group by type for legend
        type_counts = {}

        for block in layout:
            x1, y1, x2, y2 = block.coordinates
            width = x2 - x1
            height = y2 - y1

            color = self.color_map.get(block.type, "yellow")

            # Draw bounding box
            rect = patches.Rectangle(
                (x1, y1),
                width,
                height,
                linewidth=2,
                edgecolor=color,
                facecolor="none",
                linestyle="-",
                alpha=0.8,
            )
            ax.add_patch(rect)

            # Add label
            score_text = (
                f" ({block.score:.2f})"
                if show_scores and hasattr(block, "score")
                else ""
            )
            label = f"{block.type}{score_text}"

            ax.text(
                x1,
                y1 - 5,
                label,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7),
                fontsize=9,
                color="white",
                weight="bold",
            )

            # Count types for summary
            type_counts[block.type] = type_counts.get(block.type, 0) + 1

        ax.axis("off")
        plt.title(
            "Document Layout Analysis (Ensemble Detection)",
            fontsize=14,
            weight="bold",
            pad=20,
        )

        # Add summary text
        summary = "Detected: " + ", ".join(
            [f"{k}: {v}" for k, v in type_counts.items()]
        )
        plt.figtext(
            0.5,
            0.02,
            summary,
            ha="center",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        plt.tight_layout()
        plt.show()

    def get_layout_summary(self, layout: lp.Layout) -> Dict:
        """
        Get summary statistics of detected layout.

        Returns:
            Dictionary with layout statistics
        """
        summary = {"total_elements": len(layout), "by_type": {}, "avg_scores": {}}

        for block in layout:
            block_type = block.type
            summary["by_type"][block_type] = summary["by_type"].get(block_type, 0) + 1

            if hasattr(block, "score") and block.score is not None:
                if block_type not in summary["avg_scores"]:
                    summary["avg_scores"][block_type] = []
                summary["avg_scores"][block_type].append(block.score)

        # Calculate average scores
        for block_type, scores in summary["avg_scores"].items():
            summary["avg_scores"][block_type] = np.mean(scores)

        return summary


def parse_arguments():
    """Parse command line arguments with comprehensive help."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Document Layout Extraction using Ensemble Models (Mask R-CNN + Faster R-CNN)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default parameters
  python layout_extraction.py --input document.jpg

  # Use single model instead of ensemble
  python layout_extraction.py --input document.jpg --no-ensemble

  # Adjust detection thresholds
  python layout_extraction.py --input document.jpg --score-threshold 0.7 --nms-threshold 0.4

  # Adjust IoU merging threshold
  python layout_extraction.py --input document.jpg --merge-iou 0.5

  # Save output without displaying
  python layout_extraction.py --input document.jpg --output results.png --no-display

  # Hide confidence scores in visualization
  python layout_extraction.py --input document.jpg --no-scores

  # Full customization
  python layout_extraction.py --input document.jpg --score-threshold 0.6 \\
      --nms-threshold 0.45 --merge-iou 0.35 --output layout.png --figsize 20 15

Installation Requirements:
  pip install layoutparser detectron2 opencv-python matplotlib torch torchvision
        """,
    )

    # Required arguments
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input document image (jpg, png, pdf, etc.)",
    )

    # Model configuration
    model_group = parser.add_argument_group("Model Configuration")
    model_group.add_argument(
        "--score-threshold",
        "-s",
        type=float,
        default=0.5,
        metavar="FLOAT",
        help="ROI_HEADS_SCORE_THRESH_TEST: Minimum confidence score for detections (default: 0.5, range: 0.0-1.0)",
    )
    model_group.add_argument(
        "--nms-threshold",
        "-n",
        type=float,
        default=0.5,
        metavar="FLOAT",
        help="ROI_HEADS_NMS_THRESH_TEST: Non-Maximum Suppression threshold (default: 0.5, range: 0.0-1.0)",
    )
    model_group.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Use only Mask R-CNN instead of ensemble (Mask R-CNN + Faster R-CNN)",
    )

    # Merging configuration
    merge_group = parser.add_argument_group("Overlap Merging Configuration")
    merge_group.add_argument(
        "--merge-iou",
        "-m",
        type=float,
        default=0.3,
        metavar="FLOAT",
        help="IoU threshold for merging overlapping detections (default: 0.3, range: 0.0-1.0)",
    )

    # Visualization configuration
    viz_group = parser.add_argument_group("Visualization Configuration")
    viz_group.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to save output visualization image (optional)",
    )
    viz_group.add_argument(
        "--figsize",
        type=int,
        nargs=2,
        default=[15, 10],
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches (default: 15 10)",
    )
    viz_group.add_argument(
        "--no-scores",
        action="store_true",
        help="Hide confidence scores in visualization",
    )
    viz_group.add_argument(
        "--no-display",
        action="store_true",
        help="Do not display the visualization (only save if --output is specified)",
    )

    # Output configuration
    output_group = parser.add_argument_group("Output Configuration")
    output_group.add_argument(
        "--json-output",
        type=str,
        default=None,
        metavar="PATH",
        help="Save layout data as JSON file (optional)",
    )
    output_group.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed information during processing",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.score_threshold < 0 or args.score_threshold > 1:
        parser.error("--score-threshold must be between 0.0 and 1.0")
    if args.nms_threshold < 0 or args.nms_threshold > 1:
        parser.error("--nms-threshold must be between 0.0 and 1.0")
    if args.merge_iou < 0 or args.merge_iou > 1:
        parser.error("--merge-iou must be between 0.0 and 1.0")

    return args


def save_layout_json(layout: lp.Layout, output_path: str):
    """Save layout data to JSON file."""
    import json

    layout_data = {"total_elements": len(layout), "elements": []}

    for idx, block in enumerate(layout):
        element = {
            "id": idx,
            "type": block.type,
            "bbox": {
                "x1": float(block.coordinates[0]),
                "y1": float(block.coordinates[1]),
                "x2": float(block.coordinates[2]),
                "y2": float(block.coordinates[3]),
            },
            "score": float(block.score) if hasattr(block, "score") else None,
        }
        layout_data["elements"].append(element)

    with open(output_path, "w") as f:
        json.dump(layout_data, f, indent=2)

    print(f"Layout data saved to: {output_path}")


# Main execution
if __name__ == "__main__":
    import sys

    # Parse arguments
    args = parse_arguments()

    if args.verbose:
        print("=== Document Layout Extraction ===")
        print(f"Input: {args.input}")
        print(f"Score Threshold: {args.score_threshold}")
        print(f"NMS Threshold: {args.nms_threshold}")
        print(f"Merge IoU: {args.merge_iou}")
        print(f"Ensemble Mode: {not args.no_ensemble}")
        print()

    try:
        # Initialize extractor
        if args.verbose:
            print("Initializing models...")

        extractor = DocumentLayoutExtractor(
            score_threshold=args.score_threshold, nms_threshold=args.nms_threshold
        )

        # Extract layout
        if args.verbose:
            print(f"Processing image: {args.input}")

        image, layout = extractor.extract_layout(
            args.input,
            use_ensemble=not args.no_ensemble,
            merge_iou_threshold=args.merge_iou,
        )

        # Get and print summary
        summary = extractor.get_layout_summary(layout)
        print("\n=== Layout Summary ===")
        print(f"Total elements: {summary['total_elements']}")
        print(f"By type: {summary['by_type']}")
        if args.verbose and summary["avg_scores"]:
            print(f"Average scores by type:")
            for block_type, score in summary["avg_scores"].items():
                print(f"  {block_type}: {score:.3f}")

        # Save JSON if requested
        if args.json_output:
            save_layout_json(layout, args.json_output)

        # Visualize
        if not args.no_display or args.output:
            extractor.visualize_layout(
                image,
                layout,
                figsize=tuple(args.figsize),
                show_scores=not args.no_scores,
            )

            # Save output
            if args.output:
                plt.savefig(args.output, dpi=300, bbox_inches="tight")
                print(f"Visualization saved to: {args.output}")

            # Display
            if not args.no_display:
                plt.show()
            else:
                plt.close()

        print("\n✓ Processing completed successfully!")

    except FileNotFoundError:
        print(f"Error: Image file not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        print("\nMake sure to:")
        print(
            "1. Install required packages: pip install layoutparser detectron2 opencv-python matplotlib"
        )
        print("2. Provide a valid document image path")
        print("3. Have proper GPU/CPU setup for detectron2")
        sys.exit(1)
