"""Unified CLI entry point for VS Code / Terminal execution."""

import argparse
from pathlib import Path

from src.dashboard import launch_web_dashboard, save_image_dashboard
from src.feature_extraction import FeatureExtractor
from src.image_processing import ImageProcessor
from src.pipeline import SurveillancePipeline
from src.sample_generator import ensure_sample_assets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI-Powered Smart Surveillance and Object Detection System"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "image", "video", "webcam", "dashboard"],
        default="demo",
        help="Execution mode (default: demo).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input image or video file.",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default="yolov8n.pt",
        help="Ultralytics YOLO weights file or model name.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Object detection confidence threshold.",
    )
    parser.add_argument(
        "--privacy-blur",
        action="store_true",
        help="Blur detected faces for privacy.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live OpenCV window during video/webcam processing.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port for the Flask web dashboard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scene_path, plate_path, video_path = ensure_sample_assets("data")
    pipeline = SurveillancePipeline(
        yolo_model=args.yolo_model,
        yolo_conf=args.conf,
        privacy_blur_faces=args.privacy_blur,
    )

    if args.mode == "image":
        img_path = Path(args.input) if args.input else scene_path
        image = ImageProcessor.load_image(img_path)
        analysis = pipeline.analyze_image(image)
        dash_path = save_image_dashboard(analysis, "outputs/image_dashboard.png")
        ml_stats = FeatureExtractor().train_hog_svm_demo()
        print(f"Processed image: {img_path}")
        print(f"Detector backend: {analysis['object_detection'].backend}")
        print(f"Objects detected: {analysis['object_detection'].class_counts}")
        print(f"Faces detected:   {analysis['face_detection'].face_count}")
        print(f"Segmented regions:{analysis['segmentation'].object_count}")
        print(f"OCR output:       {analysis['ocr'].text}")
        print(f"HOG+SVM demo acc: {ml_stats['test_accuracy']:.2%}")
        print(f"Dashboard saved:  {dash_path}")

    elif args.mode == "video":
        vid_path = Path(args.input) if args.input else video_path
        summary = pipeline.process_video(
            source=vid_path,
            output_video_path="outputs/surveillance_output.mp4",
            report_json_path="outputs/video_report.json",
            show_window=args.show,
        )
        if summary["key_frame_analysis"] is not None:
            dash_path = save_image_dashboard(
                summary["key_frame_analysis"], "outputs/video_dashboard.png"
            )
            print(f"Dashboard saved:  {dash_path}")
        print(f"Processed {summary['frames_processed']} frames from {vid_path}")
        print(f"Unique tracks:    {summary['total_unique_track_ids']}")
        print(f"Motion alerts:    {summary['motion_alert_frames']} frames")
        print(f"Object counts:    {summary['cumulative_object_counts']}")
        print(f"Output video:     {summary['output_video']}")

    elif args.mode == "webcam":
        print("Starting webcam surveillance (press 'q' in window to stop)...")
        summary = pipeline.process_video(
            source=0,
            output_video_path="outputs/webcam_recording.mp4",
            report_json_path="outputs/webcam_report.json",
            show_window=True,
        )
        print(f"Webcam session ended after {summary['frames_processed']} frames.")

    elif args.mode == "dashboard":
        launch_web_dashboard(scene_path, port=args.port)

    else:  # demo
        print("=== Running Full 9-Module Smart Surveillance Demo ===")
        scene = ImageProcessor.load_image(scene_path)
        plate = ImageProcessor.load_image(plate_path)

        img_res = pipeline.analyze_image(scene)
        plate_ocr = pipeline.ocr_processor.extract_text(plate)
        ml_stats = FeatureExtractor().train_hog_svm_demo()

        vid_summary = pipeline.process_video(
            source=video_path,
            output_video_path="outputs/demo_surveillance_output.mp4",
            report_json_path="outputs/demo_video_report.json",
            max_frames=45,
            show_window=False,
        )
        dash_target = vid_summary["key_frame_analysis"] or img_res
        dash_path = save_image_dashboard(dash_target, "outputs/demo_dashboard.png")

        print(f"[1-2] Segmented objects:     {img_res['segmentation'].object_count}")
        print(f"[3]   HOG+SVM accuracy:      {ml_stats['test_accuracy']:.2%}")
        print(f"[4]   Haar faces (scene):    {img_res['face_detection'].face_count}")
        print(f"[5]   Objects ({img_res['object_detection'].backend}): {img_res['object_detection'].class_counts}")
        print(f"[6]   Motion alert frames:   {vid_summary['motion_alert_frames']}/{vid_summary['frames_processed']}")
        print(f"[7]   Unique tracked IDs:    {vid_summary['total_unique_track_ids']}")
        print(f"[8]   Plate OCR ({plate_ocr.backend}): {plate_ocr.text}")
        print(f"[9]   Visual dashboard:      {dash_path}")
        print("Annotated video saved to:    outputs/demo_surveillance_output.mp4")


if __name__ == "__main__":
    main()
