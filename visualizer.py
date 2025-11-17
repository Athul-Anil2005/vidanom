import matplotlib.pyplot as plt
import cv2
import numpy as np

class Visualizer:
    def plot_anomaly_scores(self, scores, threshold, anomalous_indices):
        """Plot timeline of anomaly scores"""
        plt.figure(figsize=(12, 4))
        plt.plot(scores, label='Anomaly Score', color='blue', alpha=0.7)
        plt.axhline(y=threshold, color='red', linestyle='--', label='Threshold')
        plt.scatter(anomalous_indices - 1, scores[anomalous_indices - 1], 
                   color='red', s=100, label='Anomalies', zorder=5)
        plt.xlabel('Frame Number')
        plt.ylabel('Anomaly Score')
        plt.title('Anomaly Detection Timeline')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('anomaly_timeline.png')
        plt.show()
    
    def display_anomalous_frames(self, frame_folder, anomalous_indices, max_display=10):
        """Display anomalous frames in a grid"""
        num_frames = min(len(anomalous_indices), max_display)
        cols = 5
        rows = (num_frames + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 3*rows))
        axes = axes.flatten() if num_frames > 1 else [axes]
        
        for idx, frame_num in enumerate(anomalous_indices[:max_display]):
            frame_path = f"{frame_folder}/frame_{frame_num:05d}.jpg"
            img = cv2.imread(frame_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            axes[idx].imshow(img)
            axes[idx].set_title(f"Frame {frame_num}")
            axes[idx].axis('off')
        
        # Hide unused subplots
        for idx in range(num_frames, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('anomalous_frames.png')
        plt.show()
    
    def print_summary(self, total_frames, anomalous_indices, threshold):
        """Print summary statistics"""
        print("\n" + "="*50)
        print("ANOMALY DETECTION SUMMARY")
        print("="*50)
        print(f"Total frames processed: {total_frames}")
        print(f"Anomalous frames detected: {len(anomalous_indices)}")
        print(f"Percentage anomalous: {len(anomalous_indices)/total_frames*100:.2f}%")
        print(f"Anomaly threshold: {threshold:.4f}")
        print(f"Anomalous frame numbers: {list(anomalous_indices)}")
        print("="*50 + "\n")
