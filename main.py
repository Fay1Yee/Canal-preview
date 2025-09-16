#!/usr/bin/env python3
"""
Canal Phonemes Preview - Main CLI application.
Discovers acoustic units from live audio and visualizes them as flowing typography.
"""

import argparse
import sys
import time
import yaml
from pathlib import Path
from typing import Optional

# Import our modules
from audioio import create_audio_source, list_audio_devices
from features import FeatureExtractor, extract_frame_features
from units import CanalPhonemeDiscoverer
from visual import TypographyVisualizer


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        print(f"Warning: Could not load config from {config_path}: {e}")
        return {}


def parse_screen_size(screen_str: str) -> tuple:
    """Parse screen size string like '800x480'."""
    try:
        width, height = map(int, screen_str.split('x'))
        return width, height
    except ValueError:
        raise ValueError(f"Invalid screen size format: {screen_str}. Use format like '800x480'")


def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(
        description="Canal Phonemes Preview - Discover acoustic units from audio and visualize as typography",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --src mic --screen 1024x600 --k 20 --warmup 6
  python main.py --src samples/canal.wav --load-codebook codebook.joblib
  python main.py --src mic --font /path/to/NotoSansCJK-Regular.otf
        """
    )
    
    # Audio source
    parser.add_argument('--src', default='mic', 
                       help='Audio source: "mic" for microphone or path to WAV file (default: mic)')
    
    # Screen settings
    parser.add_argument('--screen', default='800x480',
                       help='Screen size in format WIDTHxHEIGHT (default: 800x480)')
    
    # Font settings
    parser.add_argument('--font', type=str,
                       help='Path to custom font file (TTF/OTF)')
    
    # Clustering parameters
    parser.add_argument('--k', type=int, default=16,
                       help='Number of acoustic units/clusters (default: 16)')
    parser.add_argument('--warmup', type=float, default=5.0,
                       help='Warmup period in seconds (default: 5.0)')
    
    # Codebook management
    parser.add_argument('--save-codebook', type=str,
                       help='Save learned codebook to file')
    parser.add_argument('--load-codebook', type=str,
                       help='Load codebook from file (skips warmup)')
    
    # Audio device
    parser.add_argument('--device', type=int,
                       help='Audio device ID (use --list-devices to see available)')
    parser.add_argument('--list-devices', action='store_true',
                       help='List available audio devices and exit')
    
    # Config file
    parser.add_argument('--config', default='config.yml',
                       help='Configuration file path (default: config.yml)')
    
    args = parser.parse_args()
    
    # List devices if requested
    if args.list_devices:
        list_audio_devices()
        return
    
    # Load configuration
    config = load_config(args.config)
    
    # Parse screen size
    try:
        screen_width, screen_height = parse_screen_size(args.screen)
    except ValueError as e:
        print(f"Error: {e}")
        return 1
    
    # Override config with command line arguments
    if args.k:
        config['k'] = args.k
    if args.warmup:
        config['warmup_sec'] = args.warmup
    
    # Get audio parameters from config
    sample_rate = config.get('sample_rate', 16000)
    hop_length = config.get('hop_length', 512)
    
    print("Canal Phonemes Preview")
    print("=" * 50)
    print(f"Audio source: {args.src}")
    print(f"Screen size: {screen_width}x{screen_height}")
    print(f"Clusters (k): {config['k']}")
    print(f"Warmup: {config['warmup_sec']}s")
    print(f"Sample rate: {sample_rate}Hz")
    print(f"Hop length: {hop_length}")
    if args.font:
        print(f"Font: {args.font}")
    print("=" * 50)
    
    try:
        # Create audio source
        print("Initializing audio source...")
        audio_source = create_audio_source(args.src, sample_rate, hop_length)
        
        # Create feature extractor
        print("Initializing feature extractor...")
        feature_extractor = FeatureExtractor(
            sample_rate=sample_rate,
            hop_length=hop_length,
            n_fft=config.get('n_fft', 1024),
            n_mels=config.get('n_mels', 64),
            fmin=config.get('fmin', 50),
            fmax=config.get('fmax', 8000)
        )
        
        # Create phoneme discoverer
        print("Initializing phoneme discoverer...")
        discoverer = CanalPhonemeDiscoverer(
            k=config['k'],
            batch_size=config.get('batch_size', 256),
            max_no_improvement=config.get('max_no_improvement', 20),
            smoothing_window=config.get('smoothing_window', 5),
            min_duration_frames=config.get('min_duration_frames', 2)
        )
        
        # Load codebook if specified
        if args.load_codebook:
            print(f"Loading codebook from {args.load_codebook}...")
            discoverer.load_codebook(args.load_codebook)
        else:
            # Start warmup
            discoverer.start_warmup()
            discoverer.warmup_duration = config['warmup_sec']
        
        # Create visualizer
        print("Initializing visualizer...")
        visualizer = TypographyVisualizer(screen_width, screen_height, args.font)
        
        # Start audio source
        print("Starting audio capture...")
        audio_source.start()
        
        print("\nControls:")
        print("  ESC - Exit")
        print("  F   - Toggle debug overlay")
        print("  R   - Switch river curve")
        print("\nStarting in 2 seconds...")
        time.sleep(2)
        
        # Main processing loop
        frame_count = 0
        last_token_time = 0
        
        while visualizer.is_running():
            # Get audio chunk (now stereo)
            audio_chunk = audio_source.get_audio_chunk()
            if audio_chunk is None:
                time.sleep(0.01)  # Small delay if no audio
                continue
            
            # Process left and right channels separately
            left_channel, right_channel = audio_chunk
            
            # Process left channel
            left_features_list = extract_frame_features(left_channel, hop_length, feature_extractor)
            for features, metadata in left_features_list:
                frame_count += 1
                
                # Process frame through discoverer
                token_info = discoverer.process_frame(features, metadata)
                
                # Add token to visualizer if available (left channel = top curve)
                if token_info:
                    print(f"Left channel token: {token_info['label']} (ID: {token_info['token_id']})")
                    visualizer.add_token(token_info, metadata, channel='left')
                    last_token_time = time.time()
            
            # Process right channel
            right_features_list = extract_frame_features(right_channel, hop_length, feature_extractor)
            for features, metadata in right_features_list:
                # Process frame through discoverer
                token_info = discoverer.process_frame(features, metadata)
                
                # Add token to visualizer if available (right channel = bottom curve)
                if token_info:
                    print(f"Right channel token: {token_info['label']} (ID: {token_info['token_id']})")
                    visualizer.add_token(token_info, metadata, channel='right')
                    last_token_time = time.time()
            
            # Show warmup progress
            if discoverer.is_warmup:
                if frame_count % 100 == 0:
                    stats = discoverer.get_stats()
                    print(f"Warmup: {stats['warmup_frames']} frames processed...")
            elif frame_count % 500 == 0:
                # Show running stats
                stats = discoverer.get_stats()
                print(f"Running: {stats['total_frames']} frames, {len(discoverer.get_recent_tokens())} recent tokens")
            
            # Update visualizer
            visualizer.update()
        
        # Save codebook if requested
        if args.save_codebook and not discoverer.is_warmup:
            print(f"Saving codebook to {args.save_codebook}...")
            discoverer.save_codebook(args.save_codebook)
        
        # Cleanup
        print("Shutting down...")
        audio_source.stop()
        visualizer.cleanup()
        
        print("Done!")
        return 0
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
