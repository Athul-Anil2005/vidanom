import os
from frame_extractor import extract_frames
from feature_extractor import FeatureExtractor
from anomaly_detector import AnomalyDetector
from visualizer import Visualizer
import numpy as np

def process_video(video_path, fps=1, threshold_percentile=95):
    """Complete pipeline"""
    print("Starting video anomaly detection pipeline...")
    
    # Step 1: Extract frames
    print("\n[1/4] Extracting frames...")
    frame_folder = "frames"
    num_frames = extract_frames(video_path, frame_folder, fps=fps)
    
    # Step 2: Extract features
    print("\n[2/4] Extracting features from frames...")
    extractor = FeatureExtractor()
    features = []
    
    for i in range(num_frames):
        frame_path = f"{frame_folder}/frame_{i:05d}.jpg"
        feature = extractor.extract_features(frame_path)
        features.append(feature)
        if (i+1) % 10 == 0:
            print(f"  Processed {i+1}/{num_frames} frames")
    
    # Step 3: Detect anomalies
    print("\n[3/4] Computing anomaly scores...")
    detector = AnomalyDetector(threshold_percentile=threshold_percentile)
    scores = detector.compute_anomaly_scores(features)
    anomalous_indices = detector.get_anomalous_frames()
    
    # Step 4: Visualize results
    print("\n[4/4] Generating visualizations...")
    viz = Visualizer()
    viz.plot_anomaly_scores(scores, detector.threshold, anomalous_indices)
    viz.display_anomalous_frames(frame_folder, anomalous_indices)
    viz.print_summary(num_frames, anomalous_indices, detector.threshold)
    
    print("Pipeline complete!")
    return anomalous_indices

if __name__ == "__main__":
    video_path = "sample_video.mp4"
    process_video(video_path, fps=1, threshold_percentile=95)
