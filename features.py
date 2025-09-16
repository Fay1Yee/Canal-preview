"""
Feature extraction module for canal phoneme discovery.
Extracts log-mel spectrograms and additional acoustic features.
"""

import numpy as np
import librosa
from typing import Tuple, Optional
from scipy import signal


class FeatureExtractor:
    """Extracts acoustic features from audio frames."""
    
    def __init__(self, sample_rate: int = 16000, hop_length: int = 512,
                 n_fft: int = 1024, n_mels: int = 64, fmin: int = 50, fmax: int = 8000):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        
        # Pre-compute mel filter bank
        self.mel_filter = librosa.filters.mel(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        )
        
        # Buffer for delta computation
        self.prev_mel = None
        
    def extract_features(self, audio_frame: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Extract features from audio frame.
        
        Args:
            audio_frame: Audio samples (hop_length samples)
            
        Returns:
            Tuple of (feature_vector, metadata_dict)
        """
        # Ensure frame is the right length
        if len(audio_frame) < self.hop_length:
            # Pad with zeros if too short
            padded_frame = np.zeros(self.hop_length)
            padded_frame[:len(audio_frame)] = audio_frame
            audio_frame = padded_frame
        elif len(audio_frame) > self.hop_length:
            # Truncate if too long
            audio_frame = audio_frame[:self.hop_length]
        
        # Compute log-mel spectrogram
        mel_spec = self._compute_mel_spectrogram(audio_frame)
        
        # Compute additional features
        centroid = self._compute_spectral_centroid(audio_frame)
        rolloff = self._compute_spectral_rolloff(audio_frame)
        zcr = self._compute_zero_crossing_rate(audio_frame)
        rms = self._compute_rms(audio_frame)
        
        # Compute delta features
        delta_mel = self._compute_delta(mel_spec)
        
        # Combine all features
        features = np.concatenate([
            mel_spec,           # 64 mel coefficients
            [centroid],         # 1 spectral centroid
            [rolloff],          # 1 spectral rolloff
            [zcr],              # 1 zero crossing rate
            [rms],              # 1 RMS energy
            delta_mel           # 64 delta mel coefficients
        ])
        
        # Store current mel for next delta computation
        self.prev_mel = mel_spec.copy()
        
        # Metadata for visualization
        metadata = {
            'rms': rms,
            'centroid': centroid,
            'rolloff': rolloff,
            'zcr': zcr,
            'mel_energy': np.mean(mel_spec)
        }
        
        return features, metadata
    
    def _compute_mel_spectrogram(self, audio_frame: np.ndarray) -> np.ndarray:
        """Compute log-mel spectrogram."""
        # Ensure frame is long enough for FFT
        if len(audio_frame) < self.n_fft:
            # Pad with zeros if too short
            padded_frame = np.zeros(self.n_fft)
            padded_frame[:len(audio_frame)] = audio_frame
            audio_frame = padded_frame
        
        # Compute STFT
        stft = librosa.stft(audio_frame, n_fft=self.n_fft, hop_length=1)
        magnitude = np.abs(stft)
        
        # Apply mel filter bank
        mel_spec = np.dot(self.mel_filter, magnitude)
        
        # Convert to log scale
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Take mean across time (since we have one frame)
        return np.mean(log_mel, axis=1)
    
    def _compute_spectral_centroid(self, audio_frame: np.ndarray) -> float:
        """Compute spectral centroid."""
        # Ensure frame is long enough for FFT
        if len(audio_frame) < self.n_fft:
            padded_frame = np.zeros(self.n_fft)
            padded_frame[:len(audio_frame)] = audio_frame
            audio_frame = padded_frame
            
        stft = librosa.stft(audio_frame, n_fft=self.n_fft, hop_length=1)
        magnitude = np.abs(stft)
        
        # Compute centroid
        centroid = librosa.feature.spectral_centroid(S=magnitude, sr=self.sample_rate)
        return float(np.mean(centroid))
    
    def _compute_spectral_rolloff(self, audio_frame: np.ndarray) -> float:
        """Compute spectral rolloff."""
        # Ensure frame is long enough for FFT
        if len(audio_frame) < self.n_fft:
            padded_frame = np.zeros(self.n_fft)
            padded_frame[:len(audio_frame)] = audio_frame
            audio_frame = padded_frame
            
        stft = librosa.stft(audio_frame, n_fft=self.n_fft, hop_length=1)
        magnitude = np.abs(stft)
        
        # Compute rolloff
        rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=self.sample_rate)
        return float(np.mean(rolloff))
    
    def _compute_zero_crossing_rate(self, audio_frame: np.ndarray) -> float:
        """Compute zero crossing rate."""
        zcr = librosa.feature.zero_crossing_rate(audio_frame, hop_length=self.hop_length)
        return float(np.mean(zcr))
    
    def _compute_rms(self, audio_frame: np.ndarray) -> float:
        """Compute RMS energy."""
        rms = librosa.feature.rms(y=audio_frame, hop_length=self.hop_length)
        return float(np.mean(rms))
    
    def _compute_delta(self, mel_spec: np.ndarray) -> np.ndarray:
        """Compute delta features (first derivative)."""
        if self.prev_mel is None:
            # First frame - return zeros
            return np.zeros_like(mel_spec)
        else:
            # Compute delta as difference
            return mel_spec - self.prev_mel
    
    def reset(self) -> None:
        """Reset internal state (for new audio session)."""
        self.prev_mel = None


def normalize_features(features: np.ndarray, method: str = 'zscore') -> np.ndarray:
    """
    Normalize features for clustering.
    
    Args:
        features: Feature vector
        method: Normalization method ('zscore', 'minmax', 'none')
        
    Returns:
        Normalized features
    """
    if method == 'none':
        return features
    elif method == 'zscore':
        # Z-score normalization
        mean = np.mean(features)
        std = np.std(features)
        if std > 0:
            return (features - mean) / std
        else:
            return features - mean
    elif method == 'minmax':
        # Min-max normalization to [0, 1]
        min_val = np.min(features)
        max_val = np.max(features)
        if max_val > min_val:
            return (features - min_val) / (max_val - min_val)
        else:
            return features
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def extract_frame_features(audio_chunk: np.ndarray, hop_length: int, 
                          extractor: FeatureExtractor) -> list:
    """
    Extract features from audio chunk by sliding window.
    
    Args:
        audio_chunk: Audio samples
        hop_length: Hop length for frame extraction
        extractor: Feature extractor instance
        
    Returns:
        List of (features, metadata) tuples
    """
    features_list = []
    
    # Extract frames with hop_length stride
    for start in range(0, len(audio_chunk) - hop_length + 1, hop_length):
        frame = audio_chunk[start:start + hop_length]
        features, metadata = extractor.extract_features(frame)
        features_list.append((features, metadata))
    
    return features_list


if __name__ == "__main__":
    # Test feature extraction
    import sounddevice as sd
    
    # Create test audio
    duration = 1.0
    sample_rate = 16000
    t = np.linspace(0, duration, int(sample_rate * duration))
    test_audio = np.sin(2 * np.pi * 440 * t)  # 440 Hz tone
    
    # Create feature extractor
    extractor = FeatureExtractor(sample_rate=sample_rate)
    
    # Extract features
    features, metadata = extractor.extract_features(test_audio[:512])
    
    print(f"Feature vector shape: {features.shape}")
    print(f"Metadata: {metadata}")
    print(f"Feature range: [{np.min(features):.3f}, {np.max(features):.3f}]")
