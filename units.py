"""
Canal phoneme discovery module using unsupervised clustering.
Implements MiniBatchKMeans-based acoustic unit discovery with smoothing.
"""

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from scipy import signal
import joblib
from typing import List, Tuple, Optional, Dict
import time


# Canal phoneme alphabet - water-themed acoustic unit labels
CANAL_PHONESET = [
    "shua", "hua", "suo", "ruo", "luo", "long", "dong", "hong",
    "xi", "xiu", "liu", "you", "wo", "he", "yu", "qi"
]

# Extended set for larger k values
EXTENDED_PHONESET = CANAL_PHONESET + [
    "wei", "sui", "hui", "dui", "tui", "gui", "kui", "zui",
    "chui", "shui", "rui", "lui", "nui", "mui", "pui", "bui"
]


class CanalPhonemeDiscoverer:
    """Discovers canal phonemes using unsupervised clustering."""
    
    def __init__(self, k: int = 16, batch_size: int = 256, max_no_improvement: int = 20,
                 smoothing_window: int = 5, min_duration_frames: int = 2):
        self.k = k
        self.batch_size = batch_size
        self.max_no_improvement = max_no_improvement
        self.smoothing_window = smoothing_window
        self.min_duration_frames = min_duration_frames
        
        # Initialize clustering model
        self.kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            max_no_improvement=max_no_improvement,
            random_state=42,
            n_init=3
        )
        
        # State tracking
        self.is_warmup = True
        self.warmup_start_time = None
        self.warmup_duration = 5.0  # seconds
        self.feature_buffer = []
        self.token_history = []  # List of token info dicts
        self.smoothing_history = []  # List of token IDs for smoothing
        self.current_token = None
        self.token_start_frame = 0
        
        # Get phoneme labels
        self.phoneme_labels = self._get_phoneme_labels(k)
        
        # Statistics
        self.total_frames = 0
        self.warmup_frames = 0
        
    def _get_phoneme_labels(self, k: int) -> List[str]:
        """Get phoneme labels for given k."""
        if k <= len(CANAL_PHONESET):
            return CANAL_PHONESET[:k]
        elif k <= len(EXTENDED_PHONESET):
            return EXTENDED_PHONESET[:k]
        else:
            # Generate additional labels if needed
            labels = EXTENDED_PHONESET.copy()
            for i in range(len(EXTENDED_PHONESET), k):
                labels.append(f"ph{i}")
            return labels
    
    def start_warmup(self) -> None:
        """Start warmup period for codebook learning."""
        self.is_warmup = True
        self.warmup_start_time = time.time()
        self.feature_buffer = []
        self.token_history = []
        self.smoothing_history = []
        self.total_frames = 0
        self.warmup_frames = 0
        print(f"Starting warmup period ({self.warmup_duration}s) for k={self.k} clusters...")
    
    def is_warmup_complete(self) -> bool:
        """Check if warmup period is complete."""
        if self.warmup_start_time is None:
            return False
        return time.time() - self.warmup_start_time >= self.warmup_duration
    
    def process_frame(self, features: np.ndarray, metadata: Dict) -> Optional[Dict]:
        """
        Process a single feature frame.
        
        Args:
            features: Feature vector
            metadata: Frame metadata (rms, centroid, etc.)
            
        Returns:
            Token info dict if warmup complete, None during warmup
        """
        self.total_frames += 1
        
        if self.is_warmup:
            self.warmup_frames += 1
            self.feature_buffer.append(features)
            
            # Partial fit during warmup
            if len(self.feature_buffer) >= self.batch_size:
                batch_features = np.array(self.feature_buffer)
                # Ensure we have enough samples for clustering
                if len(batch_features) >= self.k:
                    self.kmeans.partial_fit(batch_features)
                else:
                    # If not enough samples, just fit with what we have
                    self.kmeans.fit(batch_features)
                self.feature_buffer = []
            
            # Check if warmup is complete
            if self.is_warmup_complete():
                self._complete_warmup()
                return None
            else:
                return None
        else:
            # Inference phase
            return self._infer_token(features, metadata)
    
    def _complete_warmup(self) -> None:
        """Complete warmup and finalize codebook."""
        # Fit remaining features
        if self.feature_buffer:
            batch_features = np.array(self.feature_buffer)
            # Ensure we have enough samples for clustering
            if len(batch_features) >= self.k:
                self.kmeans.fit(batch_features)
            else:
                # If not enough samples, use a smaller k temporarily
                temp_k = min(self.k, len(batch_features))
                if temp_k > 1:
                    temp_kmeans = MiniBatchKMeans(
                        n_clusters=temp_k,
                        batch_size=self.batch_size,
                        max_no_improvement=self.max_no_improvement,
                        random_state=42,
                        n_init=3
                    )
                    temp_kmeans.fit(batch_features)
                    # Copy the learned centers to our main kmeans
                    self.kmeans.cluster_centers_ = np.vstack([
                        temp_kmeans.cluster_centers_,
                        np.random.randn(self.k - temp_k, batch_features.shape[1]) * 0.1
                    ])
                    # Mark as fitted
                    self.kmeans._n_features_out = batch_features.shape[1]
                    self.kmeans._n_threads = 1
            self.feature_buffer = []
        
        # Ensure kmeans is marked as fitted
        if not hasattr(self.kmeans, 'cluster_centers_') or self.kmeans.cluster_centers_ is None:
            # Create dummy centers if not fitted
            dummy_features = np.random.randn(self.k, 132)  # 132 is feature dimension (64 mel + 4 additional + 64 delta)
            self.kmeans.fit(dummy_features)
        
        self.is_warmup = False
        print(f"Warmup complete! Learned codebook with {self.k} clusters from {self.warmup_frames} frames")
        print(f"Phoneme labels: {self.phoneme_labels}")
    
    def _infer_token(self, features: np.ndarray, metadata: Dict) -> Dict:
        """Infer token from features during inference phase."""
        # Predict cluster
        token_id = self.kmeans.predict([features])[0]
        
        # Apply smoothing
        smoothed_token_id = self._apply_smoothing(token_id)
        
        # Debug output every 100 frames
        if self.total_frames % 100 == 0:
            print(f"Frame {self.total_frames}: raw_token={token_id}, smoothed={smoothed_token_id}, current={self.current_token}")
        
        # Check for token changes
        if smoothed_token_id != self.current_token:
            # Token changed
            if self.current_token is not None:
                # Emit previous token if it lasted long enough
                duration = self.total_frames - self.token_start_frame
                if duration >= self.min_duration_frames:
                    token_info = {
                        'token_id': self.current_token,
                        'label': self.phoneme_labels[self.current_token],
                        'duration_frames': duration
                    }
                    self.token_history.append(token_info)
                    print(f"Token emitted: {token_info['label']} (duration: {duration} frames)")
                    
                    # Keep only recent history
                    if len(self.token_history) > 100:
                        self.token_history = self.token_history[-50:]
                    
                    # Start new token
                    self.current_token = smoothed_token_id
                    self.token_start_frame = self.total_frames
                    return token_info
                else:
                    # Previous token too short, continue with new token
                    print(f"Token too short: {self.phoneme_labels[self.current_token]} (duration: {duration} frames, min: {self.min_duration_frames})")
                    self.current_token = smoothed_token_id
                    self.token_start_frame = self.total_frames
                    return None
            else:
                # First token
                self.current_token = smoothed_token_id
                self.token_start_frame = self.total_frames
                return None
        else:
            # Same token, continue
            return None
    
    def _apply_smoothing(self, token_id: int) -> int:
        """Apply median filtering for token stability."""
        # Add to smoothing history
        self.smoothing_history.append(token_id)
        
        # Keep only recent history for smoothing
        if len(self.smoothing_history) > self.smoothing_window:
            self.smoothing_history = self.smoothing_history[-self.smoothing_window:]
        
        # Apply median filter
        if len(self.smoothing_history) >= self.smoothing_window:
            smoothed = int(np.median(self.smoothing_history))
            return smoothed
        else:
            return token_id
    
    def get_current_token_info(self) -> Optional[Dict]:
        """Get info about current token (for visualization)."""
        if self.current_token is None:
            return None
        
        duration = self.total_frames - self.token_start_frame
        return {
            'token_id': self.current_token,
            'label': self.phoneme_labels[self.current_token],
            'duration_frames': duration
        }
    
    def get_recent_tokens(self, max_tokens: int = 20) -> List[Dict]:
        """Get recent token history."""
        return self.token_history[-max_tokens:] if self.token_history else []
    
    def save_codebook(self, filepath: str) -> None:
        """Save learned codebook to file."""
        if self.is_warmup:
            raise ValueError("Cannot save codebook during warmup")
        
        save_data = {
            'kmeans': self.kmeans,
            'k': self.k,
            'phoneme_labels': self.phoneme_labels,
            'batch_size': self.batch_size,
            'max_no_improvement': self.max_no_improvement
        }
        
        joblib.dump(save_data, filepath)
        print(f"Codebook saved to {filepath}")
    
    def load_codebook(self, filepath: str) -> None:
        """Load codebook from file."""
        save_data = joblib.load(filepath)
        
        self.kmeans = save_data['kmeans']
        self.k = save_data['k']
        self.phoneme_labels = save_data['phoneme_labels']
        self.batch_size = save_data['batch_size']
        self.max_no_improvement = save_data['max_no_improvement']
        
        # Reset state
        self.is_warmup = False
        self.feature_buffer = []
        self.token_history = []
        self.smoothing_history = []
        self.current_token = None
        self.token_start_frame = 0
        
        print(f"Codebook loaded from {filepath}")
        print(f"Loaded {self.k} clusters: {self.phoneme_labels}")
    
    def get_stats(self) -> Dict:
        """Get discovery statistics."""
        return {
            'total_frames': self.total_frames,
            'warmup_frames': self.warmup_frames,
            'is_warmup': self.is_warmup,
            'current_token': self.current_token,
            'recent_tokens_count': len(self.token_history),
            'k': self.k,
            'phoneme_labels': self.phoneme_labels
        }


def run_length_encode(tokens: List[int]) -> List[Tuple[int, int]]:
    """
    Run-length encode token sequence.
    
    Args:
        tokens: List of token IDs
        
    Returns:
        List of (token_id, length) tuples
    """
    if not tokens:
        return []
    
    encoded = []
    current_token = tokens[0]
    current_length = 1
    
    for token in tokens[1:]:
        if token == current_token:
            current_length += 1
        else:
            encoded.append((current_token, current_length))
            current_token = token
            current_length = 1
    
    # Add last token
    encoded.append((current_token, current_length))
    
    return encoded


def smooth_token_sequence(tokens: List[int], window_size: int = 5) -> List[int]:
    """
    Smooth token sequence using median filtering.
    
    Args:
        tokens: List of token IDs
        window_size: Median filter window size
        
    Returns:
        Smoothed token sequence
    """
    if len(tokens) < window_size:
        return tokens
    
    smoothed = []
    for i in range(len(tokens)):
        start = max(0, i - window_size // 2)
        end = min(len(tokens), i + window_size // 2 + 1)
        window = tokens[start:end]
        smoothed.append(int(np.median(window)))
    
    return smoothed


if __name__ == "__main__":
    # Test canal phoneme discovery
    import numpy as np
    
    # Create test features
    n_frames = 1000
    feature_dim = 96
    test_features = np.random.randn(n_frames, feature_dim)
    
    # Create discoverer
    discoverer = CanalPhonemeDiscoverer(k=16)
    
    # Test warmup
    discoverer.start_warmup()
    
    tokens = []
    for i, features in enumerate(test_features):
        metadata = {'rms': np.random.rand(), 'centroid': np.random.rand() * 1000}
        token_info = discoverer.process_frame(features, metadata)
        
        if token_info:
            tokens.append(token_info['token_id'])
        
        if i % 100 == 0:
            stats = discoverer.get_stats()
            print(f"Frame {i}: warmup={stats['is_warmup']}, tokens={len(tokens)}")
    
    print(f"Discovered {len(tokens)} tokens")
    print(f"Token distribution: {np.bincount(tokens)}")
    print(f"Phoneme labels: {discoverer.phoneme_labels}")
