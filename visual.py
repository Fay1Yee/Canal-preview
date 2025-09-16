"""
Typography visualization module for canal phonemes.
Renders phoneme tokens as flowing text along river-like baselines.
"""

import pygame
import numpy as np
import math
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import time


@dataclass
class TokenSegment:
    """Represents a segment of phoneme tokens for visualization."""
    label: str
    token_id: int
    duration_frames: int
    rms: float
    centroid: float
    zcr: float
    start_time: float
    end_time: float
    x_position: float
    y_position: float
    font_size: float
    rotation: float
    alpha: float


@dataclass
class RiverCurve:
    """Represents a river-like baseline curve."""
    points: List[Tuple[float, float]]
    length: float
    direction: float  # Flow direction


class TypographyRenderer:
    """Renders canal phonemes as flowing typography."""
    
    def __init__(self, width: int, height: int, font_path: Optional[str] = None):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Canal Phonemes Preview")
        
        # Font setup
        self.font_path = font_path
        self.fonts = {}  # Cache for different sizes
        self._load_fonts()
        
        # River curves
        self.river_curves = []
        self._generate_river_curves()
        
        # Token segments
        self.token_segments = []
        self.segment_pool = []  # Object pool for reuse
        
        # Animation state
        self.time_offset = 0.0
        self.flow_speed = 0.5
        self.current_curve_index = 0
        
        # Colors
        self.background_color = (255, 255, 255)
        self.text_color = (0, 0, 0)
        self.debug_color = (128, 128, 128)
        
        # Debug overlay
        self.show_debug = False
        
    def _load_fonts(self) -> None:
        """Load fonts for different sizes."""
        try:
            if self.font_path:
                # Load custom font
                for size in [12, 16, 20, 24, 28, 32, 36, 40, 48]:
                    self.fonts[size] = pygame.font.Font(self.font_path, size)
            else:
                # Use default system font
                for size in [12, 16, 20, 24, 28, 32, 36, 40, 48]:
                    self.fonts[size] = pygame.font.SysFont('Arial', size)
        except Exception as e:
            print(f"Warning: Could not load font {self.font_path}: {e}")
            # Fallback to system font
            for size in [12, 16, 20, 24, 28, 32, 36, 40, 48]:
                self.fonts[size] = pygame.font.SysFont('Arial', size)
    
    def _generate_river_curves(self) -> None:
        """Generate river-like baseline curves."""
        self.river_curves = []
        
        # Generate 2 river curves
        for i in range(2):
            curve = self._create_river_curve(
                start_y=self.height * (0.3 + i * 0.4),
                amplitude=50,
                frequency=0.01,
                length=self.width * 1.2  # Reduce length to stay within screen
            )
            self.river_curves.append(curve)
    
    def _create_river_curve(self, start_y: float, amplitude: float, 
                           frequency: float, length: float) -> RiverCurve:
        """Create a single river curve using sine waves."""
        points = []
        num_points = int(length / 10)  # 10 pixel spacing
        
        # Start from right side of screen and flow left
        start_x = self.width - 50  # Start 50 pixels from right edge
        
        for i in range(num_points):
            x = start_x - (i * 10)  # Flow from right to left
            # Multiple sine waves for natural meandering
            y = start_y + amplitude * (
                math.sin(x * frequency) * 0.6 +
                math.sin(x * frequency * 2.3) * 0.3 +
                math.sin(x * frequency * 0.7) * 0.1
            )
            points.append((x, y))
        
        # Calculate curve length
        curve_length = 0
        for i in range(1, len(points)):
            dx = points[i][0] - points[i-1][0]
            dy = points[i][1] - points[i-1][1]
            curve_length += math.sqrt(dx*dx + dy*dy)
        
        print(f"River curve: {len(points)} points, length={curve_length:.1f}, screen_width={self.width}")
        return RiverCurve(points=points, length=curve_length, direction=1.0)
    
    def add_token_segment(self, token_info: Dict, metadata: Dict, channel: str = 'left') -> None:
        """Add a new token segment for visualization."""
        # Get or create segment from pool
        if self.segment_pool:
            segment = self.segment_pool.pop()
        else:
            segment = TokenSegment(
                label="", token_id=0, duration_frames=0,
                rms=0.0, centroid=0.0, zcr=0.0,
                start_time=0.0, end_time=0.0,
                x_position=0.0, y_position=0.0,
                font_size=24.0, rotation=0.0, alpha=255.0
            )
        
        # Update segment with new data
        segment.label = token_info['label']
        segment.token_id = token_info['token_id']
        segment.duration_frames = token_info['duration_frames']
        segment.rms = metadata.get('rms', 0.0)
        segment.centroid = metadata.get('centroid', 0.0)
        segment.zcr = metadata.get('zcr', 0.0)
        segment.start_time = time.time()
        # Make tokens flow for longer duration (2-4 seconds)
        flow_duration = 2.0 + (segment.duration_frames * 0.1)  # 2-4 seconds based on duration
        segment.end_time = segment.start_time + flow_duration
        
        # Set channel for this segment
        segment.channel = channel
        
        # Calculate visual properties
        self._calculate_segment_properties(segment, channel)
        
        # Add to active segments
        self.token_segments.append(segment)
        
        # Limit number of segments
        if len(self.token_segments) > 50:
            old_segment = self.token_segments.pop(0)
            self.segment_pool.append(old_segment)
    
    def _calculate_segment_properties(self, segment: TokenSegment, channel: str = 'left') -> None:
        """Calculate visual properties for a token segment."""
        # Font size based on RMS energy
        base_size = 24
        size_scale = 0.5
        segment.font_size = base_size + segment.rms * size_scale * 20
        segment.font_size = max(12, min(48, segment.font_size))
        
        # Rotation based on spectral centroid
        rotation_scale = 0.1
        segment.rotation = (segment.centroid - 1000) * rotation_scale
        segment.rotation = max(-15, min(15, segment.rotation))
        
        # Choose river curve based on channel
        if channel == 'left':
            curve_index = 0  # Top curve for left channel
        else:
            curve_index = 1  # Bottom curve for right channel
        
        segment.curve_index = curve_index
        
        # Position along river curve
        segment.x_position = 0.0  # Will be updated in render
        segment.y_position = 0.0
        
        # Alpha based on duration
        segment.alpha = 255.0
    
    def update(self, dt: float) -> None:
        """Update animation state."""
        self.time_offset += dt * self.flow_speed
        
        # Update segment positions and alpha
        current_time = time.time()
        segments_to_remove = []
        
        for segment in self.token_segments:
            # Update position along curve
            progress = (current_time - segment.start_time) / (segment.end_time - segment.start_time)
            progress = max(0.0, min(1.0, progress))
            
            # Calculate position along river curve
            curve_index = getattr(segment, 'curve_index', self.current_curve_index)
            curve = self.river_curves[curve_index]
            curve_progress = progress * 0.9  # Use 90% of curve length for better flow
            
            if curve_progress < 1.0:
                segment.x_position, segment.y_position = self._get_curve_position(
                    curve, curve_progress
                )
                
                # Debug output for first few segments
                if len(self.token_segments) <= 3:
                    print(f"Segment {segment.label}: progress={progress:.3f}, curve_progress={curve_progress:.3f}, pos=({segment.x_position:.1f}, {segment.y_position:.1f})")
                
                # Update alpha (fade out)
                fade_start = 0.7
                if progress > fade_start:
                    fade_progress = (progress - fade_start) / (1.0 - fade_start)
                    segment.alpha = int(255 * (1.0 - fade_progress))
                else:
                    segment.alpha = 255
            else:
                # Segment finished, mark for removal
                segments_to_remove.append(segment)
        
        # Remove finished segments
        for segment in segments_to_remove:
            self.token_segments.remove(segment)
            self.segment_pool.append(segment)
    
    def _get_curve_position(self, curve: RiverCurve, progress: float) -> Tuple[float, float]:
        """Get position along curve at given progress (0.0 to 1.0)."""
        if not curve.points:
            return (0, 0)
        
        # Find the point along the curve
        target_length = progress * curve.length
        current_length = 0.0
        
        for i in range(1, len(curve.points)):
            dx = curve.points[i][0] - curve.points[i-1][0]
            dy = curve.points[i][1] - curve.points[i-1][1]
            segment_length = math.sqrt(dx*dx + dy*dy)
            
            if current_length + segment_length >= target_length:
                # Interpolate between points
                local_progress = (target_length - current_length) / segment_length
                x = curve.points[i-1][0] + dx * local_progress
                y = curve.points[i-1][1] + dy * local_progress
                return (x, y)
            
            current_length += segment_length
        
        # Return last point if we've gone past the end
        return curve.points[-1]
    
    def render(self) -> None:
        """Render the current frame."""
        # Clear screen
        self.screen.fill(self.background_color)
        
        # Render river curves (subtle background)
        self._render_river_curves()
        
        # Render channel labels
        self._render_channel_labels()
        
        # Render token segments
        self._render_token_segments()
        
        # Render debug overlay
        if self.show_debug:
            self._render_debug_overlay()
        
        # Update display
        pygame.display.flip()
    
    def _render_river_curves(self) -> None:
        """Render river baseline curves."""
        for i, curve in enumerate(self.river_curves):
            if len(curve.points) > 1:
                # Draw curve as subtle gray line
                color = (200, 200, 200)
                pygame.draw.lines(self.screen, color, False, curve.points, 2)
    
    def _render_channel_labels(self) -> None:
        """Render channel labels."""
        font = self.fonts[16]
        
        # Left channel label (top curve)
        if len(self.river_curves) > 0:
            left_label = font.render("LEFT CHANNEL", True, (100, 100, 100))
            self.screen.blit(left_label, (10, 10))
        
        # Right channel label (bottom curve)
        if len(self.river_curves) > 1:
            right_label = font.render("RIGHT CHANNEL", True, (100, 100, 100))
            self.screen.blit(right_label, (10, self.height - 30))
    
    def _render_token_segments(self) -> None:
        """Render all token segments."""
        for segment in self.token_segments:
            self._render_token_segment(segment)
    
    def _render_token_segment(self, segment: TokenSegment) -> None:
        """Render a single token segment."""
        # Get font
        font_size = int(segment.font_size)
        if font_size not in self.fonts:
            font_size = 24  # Fallback
        
        font = self.fonts[font_size]
        
        # Render text
        text_surface = font.render(segment.label, True, self.text_color)
        
        # Apply rotation
        if abs(segment.rotation) > 0.1:
            text_surface = pygame.transform.rotate(text_surface, segment.rotation)
        
        # Apply alpha
        if segment.alpha < 255:
            text_surface.set_alpha(segment.alpha)
        
        # Get text rect
        text_rect = text_surface.get_rect()
        text_rect.center = (segment.x_position, segment.y_position)
        
        # Draw text
        self.screen.blit(text_surface, text_rect)
    
    def _render_debug_overlay(self) -> None:
        """Render debug information overlay."""
        if not self.token_segments:
            return
        
        # Get current segment info
        current_segment = self.token_segments[-1] if self.token_segments else None
        
        if current_segment:
            channel = getattr(current_segment, 'channel', 'left')
            debug_lines = [
                f"Token: {current_segment.label} (ID: {current_segment.token_id})",
                f"Channel: {channel.upper()}",
                f"RMS: {current_segment.rms:.3f}",
                f"Centroid: {current_segment.centroid:.1f}",
                f"ZCR: {current_segment.zcr:.3f}",
                f"Segments: {len(self.token_segments)}"
            ]
            
            font = self.fonts[16]
            y_offset = 10
            
            for line in debug_lines:
                text_surface = font.render(line, True, self.debug_color)
                self.screen.blit(text_surface, (10, y_offset))
                y_offset += 20
    
    def toggle_debug(self) -> None:
        """Toggle debug overlay."""
        self.show_debug = not self.show_debug
    
    def switch_river_curve(self) -> None:
        """Switch to next river curve."""
        self.current_curve_index = (self.current_curve_index + 1) % len(self.river_curves)
    
    def cleanup(self) -> None:
        """Clean up resources."""
        pygame.quit()


class TypographyVisualizer:
    """Main visualizer class that coordinates rendering."""
    
    def __init__(self, width: int, height: int, font_path: Optional[str] = None):
        self.renderer = TypographyRenderer(width, height, font_path)
        self.clock = pygame.time.Clock()
        self.running = True
        
    def add_token(self, token_info: Dict, metadata: Dict, channel: str = 'left') -> None:
        """Add a new token for visualization."""
        self.renderer.add_token_segment(token_info, metadata, channel)
    
    def update(self) -> None:
        """Update visualization."""
        dt = self.clock.tick(30) / 1000.0  # 30 FPS
        self.renderer.update(dt)
        self.renderer.render()
        
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_f:
                    self.renderer.toggle_debug()
                elif event.key == pygame.K_r:
                    self.renderer.switch_river_curve()
    
    def is_running(self) -> bool:
        """Check if visualizer is still running."""
        return self.running
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.renderer.cleanup()


if __name__ == "__main__":
    # Test visualization
    visualizer = TypographyVisualizer(800, 480)
    
    # Simulate some tokens
    test_tokens = [
        {"label": "shua", "token_id": 0, "duration_frames": 10},
        {"label": "hua", "token_id": 1, "duration_frames": 8},
        {"label": "suo", "token_id": 2, "duration_frames": 12},
    ]
    
    test_metadata = [
        {"rms": 0.5, "centroid": 1000, "zcr": 0.1},
        {"rms": 0.3, "centroid": 800, "zcr": 0.2},
        {"rms": 0.7, "centroid": 1200, "zcr": 0.05},
    ]
    
    # Add tokens with delay
    import time
    start_time = time.time()
    
    while visualizer.is_running():
        current_time = time.time()
        
        # Add tokens at intervals
        if current_time - start_time > 1.0 and len(test_tokens) > 0:
            token = test_tokens.pop(0)
            metadata = test_metadata.pop(0)
            visualizer.add_token(token, metadata)
            start_time = current_time
        
        visualizer.update()
    
    visualizer.cleanup()

