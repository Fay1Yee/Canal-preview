# Canal Phonemes Preview

A desktop application that discovers "Canal Phonemes" (acoustic units) from live audio using unsupervised clustering, then visualizes them as flowing typography along river-like baselines. Perfect for exploring the acoustic landscape of canal environments and creating typographic art from sound.

## Features

- **Unsupervised Acoustic Unit Discovery**: Uses MiniBatchKMeans clustering on log-mel spectrograms to discover canal-specific phonemes
- **Real-time Audio Processing**: Live microphone input or WAV file playback with 16kHz sampling
- **Typography Visualization**: Renders discovered phonemes as flowing text along meandering river baselines
- **Acoustic Feature Mapping**: Font size, rotation, and spacing driven by RMS energy, spectral centroid, and zero-crossing rate
- **Codebook Management**: Save and load learned acoustic models for consistent results
- **Customizable Parameters**: Adjustable clustering, warmup period, and visual parameters

## Installation

### Prerequisites

**macOS:**
```bash
brew install portaudio
```

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install libportaudio2 portaudio19-dev python3-dev
```

**Windows:**
PortAudio should be included with the sounddevice package.

### Python Dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage

```bash
# Start with microphone input
python main.py --src mic

# Use a WAV file
python main.py --src samples/canal.wav

# Custom screen size and clustering
python main.py --src mic --screen 1024x600 --k 20 --warmup 6
```

### Advanced Examples

```bash
# Load a pre-trained codebook (skips warmup)
python main.py --src mic --load-codebook codebook.joblib

# Save learned codebook for later use
python main.py --src mic --save-codebook my_canal_codebook.joblib

# Use custom CJK font
python main.py --src mic --font /path/to/NotoSansCJK-Regular.otf

# List available audio devices
python main.py --list-devices
```

## Controls

- **ESC** - Exit application
- **F** - Toggle debug overlay (shows token info, RMS, centroid, etc.)
- **R** - Switch between river baseline curves

## Configuration

The application uses `config.yml` for default parameters. Key settings:

```yaml
# Clustering
k: 16                    # Number of acoustic units
warmup_sec: 5           # Learning period in seconds
batch_size: 256         # MiniBatchKMeans batch size

# Audio processing
sample_rate: 16000      # Target sample rate
hop_length: 512         # Frame hop length
n_mels: 64             # Mel spectrogram bands

# Visualization
screen_width: 800
screen_height: 480
fps: 30
river_curves: 2         # Number of river baselines
```

## Canal Phoneme Alphabet

The system discovers acoustic units and maps them to water-themed labels:

**Base Set (k=16):**
```
shua, hua, suo, ruo, luo, long, dong, hong,
xi, xiu, liu, you, wo, he, yu, qi
```

**Extended Set (k=32):**
```
wei, sui, hui, dui, tui, gui, kui, zui,
chui, shui, rui, lui, nui, mui, pui, bui
```

These labels are **acoustic unit identifiers**, not semantic transcriptions. They represent discovered sound patterns in your canal environment.

## How It Works

### 1. Feature Extraction
- **Log-Mel Spectrogram**: 64 mel-frequency bands from 50Hz to 8kHz
- **Spectral Features**: Centroid, rolloff, zero-crossing rate
- **Temporal Features**: RMS energy, delta coefficients
- **Total**: ~96-dimensional feature vector per frame

### 2. Acoustic Unit Discovery
- **Warmup Phase**: 5 seconds of `partial_fit` to learn codebook
- **Clustering**: MiniBatchKMeans with k=16-24 clusters
- **Smoothing**: Median filtering + minimum duration constraints
- **Tokenization**: Continuous audio → discrete phoneme sequence

### 3. Typography Visualization
- **River Baselines**: Sine-wave curves with natural meandering
- **Token Mapping**: Each phoneme becomes a text segment
- **Acoustic Mapping**:
  - Font size ← RMS energy
  - Rotation ← Spectral centroid
  - Kerning ← Zero-crossing rate
  - Flow speed ← Token change rate
- **Animation**: Tokens flow along curves with fade effects

## Customization

### Custom Phoneme Labels

Edit `units.py` to modify the `CANAL_PHONESET`:

```python
CANAL_PHONESET = [
    "氵", "水", "流", "波", "浪", "涛", "潮", "涌",
    "滴", "溅", "拍", "击", "响", "鸣", "音", "声"
]
```

### Font Selection

**CJK Fonts (Recommended):**
- Noto Sans CJK
- Source Han Sans
- 思源黑体
- 微软雅黑

**Usage:**
```bash
python main.py --font /path/to/NotoSansCJK-Regular.otf
```

### River Curve Customization

Modify `visual.py` to adjust river behavior:

```python
def _create_river_curve(self, start_y, amplitude, frequency, length):
    # Adjust amplitude for more/less meandering
    # Modify frequency for curve tightness
    # Change length for flow distance
```

## Troubleshooting

### Common Issues

**"sounddevice not available"**
- Install PortAudio: `brew install portaudio` (macOS) or `apt install libportaudio2` (Linux)
- Restart terminal after installation

**"No audio devices found"**
- Check microphone permissions
- Run `python main.py --list-devices` to see available devices
- Try `--device N` to specify device ID

**"WAV file not found"**
- Use absolute path: `python main.py --src /full/path/to/file.wav`
- Check file exists and is readable

**High CPU usage**
- Reduce `k` (fewer clusters)
- Increase `hop_length` in config
- Lower `fps` setting

**No tokens appearing**
- Ensure audio input is working (check debug overlay with F key)
- Increase warmup time: `--warmup 10`
- Check audio levels (RMS should be > 0.01)

### Performance Tips

- **Real-time**: Use k=16, warmup=5s for best performance
- **Quality**: Use k=24, warmup=10s for better clustering
- **Embedded**: Save codebook after training, load for deployment

## File Structure

```
canal-phonemes/
├── main.py              # CLI application
├── audioio.py           # Audio I/O (mic, WAV)
├── features.py          # Feature extraction
├── units.py             # Phoneme discovery
├── visual.py            # Typography rendering
├── config.yml           # Configuration
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## Technical Details

### Audio Processing Pipeline
1. **Input**: 16kHz, mono audio chunks
2. **Windowing**: 25ms frames with 50% overlap
3. **Features**: Log-mel + spectral + temporal features
4. **Clustering**: Online MiniBatchKMeans
5. **Smoothing**: Median filter + duration constraints
6. **Output**: Discrete phoneme sequence

### Visualization Pipeline
1. **Token Stream**: Continuous phoneme IDs
2. **Run-length Encoding**: Compress repeated tokens
3. **River Mapping**: Position along meandering curves
4. **Acoustic Mapping**: Visual properties from audio features
5. **Rendering**: Pygame-based typography animation

## Future Extensions

- **SVG Export**: Save typography as vector graphics
- **Embedded Deployment**: Optimize for Raspberry Pi/Arduino
- **Custom Fonts**: Generate "氵" radical-based glyphs
- **Multi-channel**: Stereo audio with separate river curves
- **Recording**: Save phoneme sequences for playback

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Acknowledgments

- Inspired by the acoustic landscapes of the Grand Canal
- Built with Python, scikit-learn, librosa, and pygame
- Typography concepts from experimental design and sound art