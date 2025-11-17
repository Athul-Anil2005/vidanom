import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class AnomalyDetector:
    def __init__(self, threshold_percentile=95):
        """
        threshold_percentile: flag frames above this percentile as anomalies
        95 = top 5% most different frames
        """
        self.threshold_percentile = threshold_percentile
        self.anomaly_scores = None
        self.threshold = None
    
    def compute_anomaly_scores(self, feature_vectors):
        """
        Compute how different each frame is from the previous frame
        feature_vectors: list of 2048-dim numpy arrays
        """
        scores = []
        
        for i in range(1, len(feature_vectors)):
            # Reshape for cosine_similarity function
            prev_frame = feature_vectors[i-1].reshape(1, -1)
            curr_frame = feature_vectors[i].reshape(1, -1)
            
            # Compute similarity (0 to 1)
            similarity = cosine_similarity(prev_frame, curr_frame)[0][0]
            
            # Anomaly score = how different (higher = more anomalous)
            anomaly_score = 1 - similarity
            scores.append(anomaly_score)
        
        self.anomaly_scores = np.array(scores)
        
        # Calculate threshold based on percentile
        self.threshold = np.percentile(self.anomaly_scores, self.threshold_percentile)
        
        return self.anomaly_scores
    
    def get_anomalous_frames(self):
        """Return indices of frames flagged as anomalies"""
        if self.anomaly_scores is None:
            raise ValueError("Must compute scores first")
        
        # Add 1 because we compared frame i with i-1
        anomalous_indices = np.where(self.anomaly_scores > self.threshold)[0] + 1
        return anomalous_indices

# Test with dummy data
if __name__ == "__main__":
    # Simulate 10 feature vectors
    dummy_features = [np.random.randn(2048) for _ in range(10)]
    
    detector = AnomalyDetector(threshold_percentile=90)
    scores = detector.compute_anomaly_scores(dummy_features)
    anomalies = detector.get_anomalous_frames()
    
    print(f"Anomaly scores: {scores}")
    print(f"Threshold: {detector.threshold}")
    print(f"Anomalous frame indices: {anomalies}")
