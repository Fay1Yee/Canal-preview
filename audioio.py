"""
Audio I/O module for canal phoneme discovery.
Handles microphone input and WAV file playback with resampling.
"""

import sounddevice as sd
import numpy as np
import librosa
from typing import Optional, Generator, Tuple
import threading
import queue
import time


class AudioSource:
    """Base class for audio sources."""
    
    def __init__(self, sample_rate: int = 16000, hop_length: int = 512):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.chunk_size = hop_length * 2  # Process in larger chunks
        self.is_running = False
        
    def start(self) -> None:
        """Start audio capture/playback."""
        raise NotImplementedError
        
    def stop(self) -> None:
        """Stop audio capture/playback."""
        raise NotImplementedError
        
    def get_audio_chunk(self) -> Optional[np.ndarray]:
        """Get next audio chunk. Returns None if no data available."""
        raise NotImplementedError


class MicSource(AudioSource):
    """Microphone audio source with real-time capture."""
    
    def __init__(self, sample_rate: int = 16000, hop_length: int = 512, 
                 device: Optional[int] = None):
        super().__init__(sample_rate, hop_length)
        self.device = device
        self.audio_queue = queue.Queue(maxsize=10)
        self.stream = None
        
    def _audio_callback(self, indata, frames, time, status):
        """Callback for audio stream."""
        if status:
            print(f"Audio callback status: {status}")
        
        # Convert mono input to simulated stereo
        mono_chunk = indata.flatten()
        
        # Create simulated stereo effect by adding slight variations
        # Left channel: original signal
        left_channel = mono_chunk.copy()
        
        # Right channel: slightly delayed and filtered version
        # Add a small delay (simulate spatial separation)
        delay_samples = int(self.sample_rate * 0.001)  # 1ms delay
        if len(mono_chunk) > delay_samples:
            right_channel = np.concatenate([
                np.zeros(delay_samples),
                mono_chunk[:-delay_samples] * 0.8  # Slightly quieter
            ])
        else:
            right_channel = mono_chunk * 0.8
        
        audio_chunk = (left_channel, right_channel)
            
        try:
            self.audio_queue.put_nowait(audio_chunk)
        except queue.Full:
            # Drop oldest chunk if queue is full
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio_chunk)
            except queue.Empty:
                pass
    
    def start(self) -> None:
        """Start microphone capture."""
        try:
            self.stream = sd.InputStream(
                device=self.device,
                channels=1,  # Mono input (most microphones are mono)
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                callback=self._audio_callback,
                dtype=np.float32
            )
            self.stream.start()
            self.is_running = True
            print(f"Microphone started: {self.sample_rate}Hz, device={self.device}")
        except Exception as e:
            raise RuntimeError(f"Failed to start microphone: {e}")
    
    def stop(self) -> None:
        """Stop microphone capture."""
        self.is_running = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
    
    def get_audio_chunk(self) -> Optional[np.ndarray]:
        """Get next audio chunk from microphone."""
        try:
            return self.audio_queue.get_nowait()
        except queue.Empty:
            return None


class WavSource(AudioSource):
    """WAV file audio source with resampling."""
    
    def __init__(self, filepath: str, sample_rate: int = 16000, hop_length: int = 512):
        super().__init__(sample_rate, hop_length)
        self.filepath = filepath
        self.audio_data = None
        self.position = 0
        self.load_audio()
    
    def load_audio(self) -> None:
        """Load and resample audio file."""
        try:
            # Load audio file
            audio, orig_sr = librosa.load(self.filepath, sr=None, mono=True)
            
            # Resample if necessary
            if orig_sr != self.sample_rate:
                print(f"Resampling from {orig_sr}Hz to {self.sample_rate}Hz")
                audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=self.sample_rate)
            
            self.audio_data = audio
            self.position = 0
            print(f"Loaded WAV file: {self.filepath}, duration: {len(audio)/self.sample_rate:.2f}s")
            
        except Exception as e:
            raise RuntimeError(f"Failed to load WAV file {self.filepath}: {e}")
    
    def start(self) -> None:
        """Start WAV playback."""
        self.is_running = True
        self.position = 0
        print(f"WAV playback started: {self.filepath}")
    
    def stop(self) -> None:
        """Stop WAV playback."""
        self.is_running = False
    
    def get_audio_chunk(self) -> Optional[np.ndarray]:
        """Get next audio chunk from WAV file."""
        if not self.is_running or self.audio_data is None:
            return None
            
        if self.position >= len(self.audio_data):
            # End of file - loop back to beginning
            self.position = 0
        
        end_pos = min(self.position + self.chunk_size, len(self.audio_data))
        chunk = self.audio_data[self.position:end_pos]
        self.position = end_pos
        
        return chunk


def create_audio_source(src: str, sample_rate: int = 16000, hop_length: int = 512) -> AudioSource:
    """Create audio source from string specification."""
    if src.lower() == "mic":
        return MicSource(sample_rate, hop_length)
    else:
        return WavSource(src, sample_rate, hop_length)


def list_audio_devices() -> None:
    """List available audio devices."""
    print("Available audio devices:")
    devices = sd.query_devices()
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:
            print(f"  {i}: {device['name']} (inputs: {device['max_input_channels']})")


if __name__ == "__main__":
    # Test audio device listing
    list_audio_devices()

