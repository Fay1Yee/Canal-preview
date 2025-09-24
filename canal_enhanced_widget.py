#!/usr/bin/env python3
"""
Canal Enhanced Widget - 运河声音可视化增强版
整合Canal的Typography可视化与WaterBook的三栏布局和会话管理功能
"""

import sys
import time
import threading
import queue
import os
from datetime import datetime
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple
import json

import numpy as np
import sounddevice as sd
import pygame
import cv2

# Canal项目导入
from canal_analyzer import CanalAudioAnalyzer, SoundEvent, SoundType
from canal_visualizer import CanalVisualizer

# 配置常量
WIDTH = 1680
HEIGHT = 1200
FPS = 30
SAMPLE_RATE = 16000
AUDIO_CHUNK_SIZE = 1024

# 布局配置 - 上中下三行
TOP_PANEL_HEIGHT = int(HEIGHT * 0.15)    # 频谱图 15%
MIDDLE_PANEL_HEIGHT = int(HEIGHT * 0.45) # 可视化效果 45%
BOTTOM_PANEL_HEIGHT = int(HEIGHT * 0.40) # 图像切片 40%

# 底部面板现在完全用于图像切片显示
# 移除子区域分割，整个底部区域用于图像切片网格
IMAGE_SLICE_WIDTH = WIDTH                # 图像切片占满整个宽度
IMAGE_SLICE_HEIGHT = BOTTOM_PANEL_HEIGHT # 图像切片占满底部高度

# 颜色定义
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (128, 128, 128)
DARK_GRAY = (64, 64, 64)
BLUE = (0, 100, 200)
GREEN = (0, 200, 100)
RED = (200, 100, 0)
YELLOW = (255, 255, 0)


@dataclass
class SessionMeta:
    """会话元数据"""
    session_id: str
    start_time: float
    end_time: Optional[float] = None
    total_events: int = 0
    dominant_sound_type: Optional[str] = None
    avg_intensity: float = 0.0
    notes: str = ""


class AimState:
    """状态枚举"""
    IDLE = "idle"
    PRE_RECORDING = "pre_recording"
    RECORDING = "recording"
    REVIEW = "review"
    EXPORT = "export"


class AudioRecorder:
    """音频录制器 - 集成WaterBook风格的频谱映射"""
    
    def __init__(self, sample_rate: int = SAMPLE_RATE, chunk_size: int = AUDIO_CHUNK_SIZE):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.audio_queue = queue.Queue(maxsize=50)
        self.stream = None
        self.is_recording = False
        self.recorded_data = []
        
        # WaterBook风格的频谱映射
        self.level = 0.0
        self.software_gain = 1.0
        self.spec_bins = 128
        self.spec_width = 400
        self.spec_image = np.zeros((self.spec_bins, self.spec_width), dtype=np.float32)
        
        # Hann窗函数
        try:
            from scipy.signal import get_window
            self.window = get_window('hann', chunk_size, fftbins=True).astype(np.float32)
        except ImportError:
            # 简单的Hann窗实现
            n = np.arange(chunk_size)
            self.window = 0.5 * (1 - np.cos(2 * np.pi * n / (chunk_size - 1)))
        
        # Canal音频分析器
        self.canal_analyzer = CanalAudioAnalyzer(sample_rate=sample_rate, window_size=0.5)
        self.sound_events = []  # 存储检测到的声音事件
        self.analysis_buffer = np.array([])  # 分析缓冲区
        
    def _audio_callback(self, indata, frames, time, status):
        """音频回调函数 - 集成WaterBook风格的频谱处理和Canal分析"""
        if status:
            print(f"Audio status: {status}")
        
        # 转换为单声道
        if indata.ndim > 1:
            audio_chunk = np.mean(indata, axis=1)
        else:
            audio_chunk = indata.flatten()
        
        # 应用软件增益
        audio_chunk *= self.software_gain
        
        # 计算音频电平（WaterBook风格）
        self.level = float(np.clip(np.abs(audio_chunk).mean() * 4.0, 0, 1))
        
        # 更新频谱图像
        self._update_spectrum(audio_chunk)
        
        # Canal声音事件分析
        self._analyze_sound_events(audio_chunk)
            
        if self.is_recording:
            self.recorded_data.append(audio_chunk.copy())
            
        try:
            self.audio_queue.put_nowait(audio_chunk.copy())
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio_chunk.copy())
            except queue.Empty:
                pass
    
    def _update_spectrum(self, audio_data):
        """更新频谱图像 - WaterBook风格的频谱映射"""
        if len(audio_data) < len(self.window):
            # 填充到窗口大小
            padded = np.pad(audio_data, (0, len(self.window) - len(audio_data)))
        else:
            padded = audio_data[:len(self.window)]
        
        # 应用窗函数
        windowed = padded * self.window
        
        # 计算FFT
        fft_result = np.fft.rfft(windowed)
        magnitude = np.abs(fft_result)
        
        # 频率分组（类似mel-scale）
        freqs = np.linspace(0, self.sample_rate / 2, len(magnitude))
        edges = np.geomspace(50, self.sample_rate / 2, self.spec_bins + 1)
        
        bins = []
        for i in range(self.spec_bins):
            mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
            bin_mag = magnitude[mask]
            bins.append(bin_mag.mean() if len(bin_mag) > 0 else 0.0)
        
        # 对数变换和归一化
        col = np.array(bins, dtype=np.float32)
        col = np.log1p(col)
        col_range = np.ptp(col)
        if col_range > 1e-6:
            col = (col - col.min()) / col_range
        
        # 滚动更新频谱图像
        self.spec_image = np.roll(self.spec_image, -1, axis=1)
        self.spec_image[:, -1] = col
    
    def _analyze_sound_events(self, audio_data):
        """分析声音事件 - 集成Canal分析器"""
        # 累积音频数据到分析缓冲区
        self.analysis_buffer = np.concatenate([self.analysis_buffer, audio_data])
        
        # 当缓冲区达到分析窗口大小时进行分析
        analysis_window_samples = int(self.canal_analyzer.sample_rate * self.canal_analyzer.window_size)
        
        if len(self.analysis_buffer) >= analysis_window_samples:
            # 取出分析窗口的数据
            analysis_chunk = self.analysis_buffer[:analysis_window_samples]
            
            # 使用Canal分析器分析声音事件
            sound_event = self.canal_analyzer.analyze_audio_chunk(analysis_chunk)
            
            if sound_event:
                # 存储声音事件
                self.sound_events.append(sound_event)
                
                # 保持事件列表长度
                if len(self.sound_events) > 50:
                    self.sound_events.pop(0)
                
                # 打印检测到的声音事件（调试用）
                print(f"检测到声音: {sound_event.sound_type.value}, 强度: {sound_event.intensity:.2f}, 置信度: {sound_event.confidence:.2f}")
            
            # 移除已分析的数据，保留重叠部分
            overlap_samples = analysis_window_samples // 4  # 25%重叠
            self.analysis_buffer = self.analysis_buffer[analysis_window_samples - overlap_samples:]
    
    def start(self):
        """开始音频流"""
        try:
            self.stream = sd.InputStream(
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                callback=self._audio_callback,
                dtype=np.float32
            )
            self.stream.start()
            print("Audio stream started")
        except Exception as e:
            print(f"Failed to start audio stream: {e}")
    
    def start_recording(self):
        """开始录制"""
        self.is_recording = True
        self.recorded_data = []
        print("Recording started")
    
    def stop_recording(self):
        """停止录制"""
        self.is_recording = False
        print("Recording stopped")
        return np.concatenate(self.recorded_data) if self.recorded_data else np.array([])
    
    def read(self) -> Optional[np.ndarray]:
        """读取音频数据"""
        try:
            return self.audio_queue.get_nowait()
        except queue.Empty:
            return None
    
    def stop(self):
        """停止音频流"""
        if self.stream:
            self.stream.stop()
            self.stream.close()
            print("Audio stream stopped")


class CameraSlicer:
    """摄像头切片器 - 优化Mac前置摄像头支持"""
    
    def __init__(self, camera_id: int = 1):  # Mac前置摄像头通常是1
        self.camera_id = camera_id
        self.cap = None
        self.is_active = False
        self.current_frame = None
        self.slices = []  # 存储图像切片
        self.max_slices = 18  # 增加到18个切片
        self.slice_interval = 0.5  # 减少切片间隔
        self.last_slice_time = 0
        self.frame_buffer = None  # 添加帧缓冲
        
    def start(self) -> bool:
        """启动摄像头 - 优先使用Mac前置摄像头"""
        try:
            # Mac摄像头ID优先级：1(前置) > 0(后置/外接) > 2(其他)
            camera_ids = [1, 0, 2]  # 优先前置摄像头
            
            for cam_id in camera_ids:
                print(f"Trying camera {cam_id}...")
                self.cap = cv2.VideoCapture(cam_id)
                
                if self.cap.isOpened():
                    # 优化摄像头参数设置
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # 提高分辨率
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    self.cap.set(cv2.CAP_PROP_FPS, 30)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 减少缓冲延迟
                    
                    # 设置自动曝光和白平衡
                    self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 自动曝光
                    self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)  # 自动对焦
                    
                    # 测试读取一帧
                    ret, frame = self.cap.read()
                    if ret and frame is not None:
                        self.camera_id = cam_id
                        self.is_active = True
                        camera_type = "前置摄像头" if cam_id == 1 else f"摄像头{cam_id}"
                        print(f"{camera_type} 启动成功 - 分辨率: {frame.shape[1]}x{frame.shape[0]}")
                        return True
                    else:
                        self.cap.release()
                        
            print("未找到可用摄像头")
            return False
            
        except Exception as e:
            print(f"摄像头启动失败: {e}")
            return False
    
    def update(self) -> bool:
        """更新摄像头帧 - 优化颜色处理"""
        if not self.is_active or not self.cap:
            return False
            
        ret, frame = self.cap.read()
        if ret and frame is not None:
            # 直接存储BGR格式，在绘制时再转换
            self.current_frame = frame.copy()
            self.frame_buffer = frame.copy()  # 保存缓冲帧
            return True
        return False
    
    def maybe_slice(self, force: bool = False, sound_event: Optional[Dict] = None) -> bool:
        """可能进行切片 - 支持音画对应"""
        current_time = time.time()
        if (force or (current_time - self.last_slice_time >= self.slice_interval)) and self.current_frame is not None:
            # 创建切片，包含声音信息
            slice_data = {
                'image': self.current_frame.copy(),
                'timestamp': current_time,
                'session_time': current_time,
                'sound_event': sound_event.copy() if sound_event else None,
                'audio_intensity': sound_event.get('intensity', 0.0) if sound_event else 0.0,
                'sound_type': sound_event.get('sound_type', 'silence') if sound_event else 'silence'
            }
            
            self.slices.append(slice_data)
            if len(self.slices) > self.max_slices:
                self.slices.pop(0)
                
            self.last_slice_time = current_time
            # 切片创建成功
            return True
        return False
    
    def get_current_frame(self) -> Optional[np.ndarray]:
        """获取当前帧"""
        return self.current_frame
    
    def get_slices(self) -> List[Dict]:
        """获取所有切片"""
        return self.slices
    
    def release(self):
        """释放摄像头"""
        if self.cap:
            self.cap.release()
            self.is_active = False
            print("Camera released")


class CanalEnhancedWidget:
    """Canal增强版桌面小组件"""
    
    def __init__(self):
        print("Initializing Canal Enhanced Widget...")
        
        # 初始化Pygame
        pygame.init()
        print("Pygame initialized")
        
        # 设置环境变量以确保窗口正确显示
        os.environ['SDL_VIDEO_WINDOW_POS'] = '100,100'
        
        # 创建窗口，不使用RESIZABLE以确保固定尺寸
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.DOUBLEBUF)
        pygame.display.set_caption("Canal Enhanced - 运河声音可视化增强版")
        self.clock = pygame.time.Clock()
        
        # 获取实际窗口尺寸
        actual_size = self.screen.get_size()
        print(f"Display initialized: {WIDTH}x{HEIGHT}")
        print(f"Actual window size: {actual_size[0]}x{actual_size[1]}")
        print(f"Panel heights - Top: {TOP_PANEL_HEIGHT}, Middle: {MIDDLE_PANEL_HEIGHT}, Bottom: {BOTTOM_PANEL_HEIGHT}")
        print(f"Bottom panel starts at Y: {TOP_PANEL_HEIGHT + MIDDLE_PANEL_HEIGHT}")
        
        # 强制刷新显示以确保窗口正确创建
        pygame.display.flip()
        
        # 如果实际尺寸与期望不符，调整全局变量
        if actual_size != (WIDTH, HEIGHT):
            print(f"Warning: Window size mismatch. Expected {WIDTH}x{HEIGHT}, got {actual_size[0]}x{actual_size[1]}")
            print("This may be due to system window manager constraints.")
        
        # 字体 - 适配4.3寸屏幕
        self.font = pygame.font.Font(None, 16)
        self.small_font = pygame.font.Font(None, 12)
        self.large_font = pygame.font.Font(None, 20)
        print("Fonts loaded")
        
        # 核心组件
        print("Initializing audio recorder...")
        self.audio_recorder = AudioRecorder()
        
        print("Initializing analyzer...")
        self.analyzer = CanalAudioAnalyzer(SAMPLE_RATE, 0.3)
        
        print("Initializing visualizer...")
        # 以嵌入模式初始化可视化器，避免创建/重设窗口导致主窗口尺寸被覆盖
        self.visualizer = CanalVisualizer(WIDTH, MIDDLE_PANEL_HEIGHT, create_window=False)
        
        print("Initializing camera slicer...")
        self.camera_slicer = CameraSlicer()
        
        # 状态管理
        self.state = AimState.IDLE
        self.session_meta = None
        self.sound_events = []
        
        # 频谱数据
        self.spectrum_data = np.zeros(512)
        self.spectrum_history = []
        self.max_spectrum_history = 100
        
        # 控制变量
        self.running = True
        self.camera_enabled = True
        self.gain = 1.0
        self.zoom = 1.0
        
        # 粒子系统初始化
        self.particles = []
        self.particle_time = 0
        self.particle_surfaces = {}  # 粒子表面缓存
        
        # 初始化控制参数
        self.spectrum_mode = 0  # 0: 条形图, 1: 瀑布图, 2: 混合模式
        self.particle_density = 30  # 粒子密度
        
        # 当前声音事件
        self.current_sound_event = None
        
        print("Canal Enhanced Widget initialized successfully")
    
    def _draw_bar_spectrum_to_surface(self, surface, x, y, width, height):
        """绘制条形频谱图到指定表面"""
        max_val = np.max(self.spectrum_data) if np.max(self.spectrum_data) > 0 else 1
        normalized = self.spectrum_data / max_val
        
        bar_width = width / len(normalized)
        for i, val in enumerate(normalized):
            bar_height = int(val * height * 0.8)
            # WaterBook风格的颜色映射
            color_intensity = min(int(255 * val), 255)
            color = (min(30 + color_intensity, 255), min(120 + color_intensity//2, 255), min(200 + color_intensity//4, 255))
            
            pygame.draw.rect(surface, color, 
                           (x + i * bar_width, y + height - bar_height, bar_width - 1, bar_height))
    
    def start(self):
        """启动应用"""
        print("Starting Canal Enhanced Widget...")
        
        # 启动音频
        self.audio_recorder.start()
        print("Audio system started")
        
        # 启动摄像头（非阻塞）
        if self.camera_enabled:
            print("Attempting to start camera...")
            camera_success = self.camera_slicer.start()
            if not camera_success:
                print("Primary camera failed, trying alternative camera IDs...")
                # 尝试其他摄像头ID
                for camera_id in [1, 2, 3]:
                    try:
                        print(f"Trying camera ID {camera_id}...")
                        self.camera_slicer = CameraSlicer(camera_id)
                        if self.camera_slicer.start():
                            print(f"Camera started successfully with ID {camera_id}")
                            camera_success = True
                            break
                    except Exception as e:
                        print(f"Camera ID {camera_id} failed: {e}")
                        continue
                
                if not camera_success:
                    print("All camera attempts failed, disabling camera features")
                    self.camera_enabled = False
                else:
                    print("Generating initial camera slices...")
                    # 立即生成一些初始切片
                    for i in range(8):
                        self.camera_slicer.update()
                        if self.camera_slicer.maybe_slice(force=True):
                            print(f"Generated slice {i+1}")
                        time.sleep(0.15)
                    print(f"Camera initialization complete. Slices available: {len(self.camera_slicer.get_slices())}")
        else:
            print("Camera disabled by configuration")
        
        print("Application started successfully")
    
    def run(self):
        """主运行循环"""
        self.start()
        frame_count = 0
        
        try:
            while self.running:
                dt = self.clock.tick(FPS) / 1000.0
                frame_count += 1
                
                # 处理事件
                self.handle_events()
                
                # 更新音频数据
                self.update_audio()
                
                # 更新摄像头
                if self.camera_enabled:
                    self.camera_slicer.update()
                    # 自动切片，传递当前声音事件信息
                    current_sound_event = None
                    if hasattr(self, 'current_sound_event') and self.current_sound_event:
                        current_sound_event = {
                            'sound_type': self.current_sound_event.sound_type.value,
                            'intensity': self.current_sound_event.intensity,
                            'confidence': self.current_sound_event.confidence,
                            'timestamp': self.current_sound_event.timestamp
                        }
                    self.camera_slicer.maybe_slice(sound_event=current_sound_event)
                
                # 更新可视化
                self.visualizer.update(dt)
                
                # 降低渲染频率以减少闪烁（录制时保持高频率）
                if frame_count % 2 == 0 or self.state == AimState.RECORDING:
                    self.render()
                
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.cleanup()
    
    def update_audio(self):
        """更新音频处理"""
        audio_chunk = self.audio_recorder.read()
        if audio_chunk is not None:
            # 应用增益
            audio_chunk *= self.gain
            
            # 使用WaterBook风格的频谱数据
            if hasattr(self.audio_recorder, 'spec_image'):
                # 从频谱图像中提取当前列作为频谱数据
                current_spectrum = self.audio_recorder.spec_image[:, -1]
                self.spectrum_data = current_spectrum
                # 将频谱图像传递给绘制函数
                self.spec_image = self.audio_recorder.spec_image
            else:
                # 回退到原始频谱计算
                fft = np.fft.fft(audio_chunk)
                magnitude = np.abs(fft[:len(fft)//2])
                self.spectrum_data = magnitude[:512] if len(magnitude) >= 512 else np.pad(magnitude, (0, 512-len(magnitude)))
            
            # 更新频谱历史
            self.spectrum_history.append(self.spectrum_data.copy())
            if len(self.spectrum_history) > self.max_spectrum_history:
                self.spectrum_history.pop(0)
            
            # 从AudioRecorder获取最新的声音事件
            recent_events = self.audio_recorder.sound_events[-5:] if self.audio_recorder.sound_events else []
            if recent_events:
                # 获取最新的声音事件
                latest_event = recent_events[-1]
                current_time = time.time()
                
                # 检查事件是否是最近的（1秒内）
                if current_time - latest_event.timestamp < 1.0:
                    self.current_sound_event = latest_event
                    self.visualizer.add_sound_event(latest_event)
                else:
                    # 事件过期，清除当前声音事件
                    if self.current_sound_event:
                        print("清除过期的声音事件")
                    self.current_sound_event = None
            else:
                # 没有声音事件，清除当前声音事件
                if self.current_sound_event:
                    print("清除当前声音事件")
                self.current_sound_event = None
    
    def handle_events(self):
        """处理Pygame事件"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                
                elif event.key == pygame.K_SPACE:
                    # 空格键控制录制
                    if self.state == AimState.IDLE:
                        self.start_pre_recording()
                    elif self.state == AimState.PRE_RECORDING:
                        self.start_recording()
                    elif self.state == AimState.RECORDING:
                        self.stop_recording()
                
                elif event.key == pygame.K_c:
                    # 切换摄像头
                    self.toggle_camera()
                
                elif event.key == pygame.K_UP:
                    # 增加增益（同时调节AudioRecorder的软件增益）
                    self.gain = min(3.0, self.gain + 0.1)
                    if hasattr(self.audio_recorder, 'software_gain'):
                        self.audio_recorder.software_gain = min(self.audio_recorder.software_gain + 0.1, 3.0)
                    print(f"增益调整为: {self.gain:.1f}")
                
                elif event.key == pygame.K_DOWN:
                    # 减少增益
                    self.gain = max(0.1, self.gain - 0.1)
                    if hasattr(self.audio_recorder, 'software_gain'):
                        self.audio_recorder.software_gain = max(self.audio_recorder.software_gain - 0.1, 0.1)
                    print(f"增益调整为: {self.gain:.1f}")
                
                elif event.key == pygame.K_LEFT:
                    # 减少缩放
                    self.zoom = max(0.5, self.zoom - 0.1)
                    print(f"缩放调整为: {self.zoom:.1f}")
                
                elif event.key == pygame.K_RIGHT:
                    # 增加缩放
                    self.zoom = min(2.0, self.zoom + 0.1)
                    print(f"缩放调整为: {self.zoom:.1f}")
                
                elif event.key == pygame.K_e:
                    # 导出当前会话
                    if self.state == AimState.REVIEW and self.session_meta:
                        self.export_session()
                
                elif event.key == pygame.K_r:
                    # 回到空闲状态
                    if self.state == AimState.REVIEW:
                        self.state = AimState.IDLE
                        self.session_meta = None
                        self.sound_events = []
                
                # 数字键控制
                elif event.key == pygame.K_1:
                    # 调节频谱显示模式
                    if hasattr(self, 'spectrum_mode'):
                        self.spectrum_mode = (self.spectrum_mode + 1) % 3
                    else:
                        self.spectrum_mode = 1
                    modes = ['条形图', '瀑布图', '混合模式']
                    print(f"频谱显示模式: {modes[self.spectrum_mode]}")
                
                elif event.key == pygame.K_2:
                    # 调节粒子密度
                    if hasattr(self, 'particle_density'):
                        self.particle_density = min(self.particle_density + 10, 100)
                    else:
                        self.particle_density = 30
                    print(f"粒子密度: {self.particle_density}")
                
                elif event.key == pygame.K_3:
                    # 调节可视化敏感度
                    if hasattr(self.visualizer, 'sensitivity'):
                        self.visualizer.sensitivity = min(self.visualizer.sensitivity + 0.1, 2.0)
                    print(f"可视化敏感度: {getattr(self.visualizer, 'sensitivity', 1.0):.1f}")
    
    def start_pre_recording(self):
        """开始预录制状态"""
        self.state = AimState.PRE_RECORDING
        print("Pre-recording state")
    
    def start_recording(self):
        """开始录制"""
        self.state = AimState.RECORDING
        self.session_meta = SessionMeta(
            session_id=f"session_{int(time.time())}",
            start_time=time.time()
        )
        self.sound_events = []
        self.audio_recorder.start_recording()
        print(f"Recording started: {self.session_meta.session_id}")
    
    def stop_recording(self):
        """停止录制"""
        if self.state == AimState.RECORDING and self.session_meta:
            self.state = AimState.REVIEW
            self.session_meta.end_time = time.time()
            self.session_meta.total_events = len(self.sound_events)
            
            # 计算统计信息
            if self.sound_events:
                self.session_meta.avg_intensity = np.mean([e.intensity for e in self.sound_events])
                sound_types = [e.sound_type.value for e in self.sound_events]
                self.session_meta.dominant_sound_type = max(set(sound_types), key=sound_types.count)
            
            recorded_audio = self.audio_recorder.stop_recording()
            print(f"Recording stopped. Duration: {self.session_meta.end_time - self.session_meta.start_time:.1f}s")
            
            # 自动保存会话数据
            self.save_session_data(recorded_audio)
    
    def toggle_camera(self):
        """切换摄像头状态"""
        self.camera_enabled = not self.camera_enabled
        if self.camera_enabled:
            self.camera_slicer.start()
        else:
            self.camera_slicer.release()
    
    def save_session_data(self, audio_data: Optional[np.ndarray] = None):
        """保存会话数据"""
        if not self.session_meta:
            return
        
        # 创建会话目录
        session_dir = f"sessions/{self.session_meta.session_id}"
        os.makedirs(session_dir, exist_ok=True)
        
        # 保存音频文件
        if audio_data is not None and len(audio_data) > 0:
            import soundfile as sf
            audio_path = f"{session_dir}/audio.wav"
            sf.write(audio_path, audio_data, SAMPLE_RATE)
            print(f"Audio saved: {audio_path}")
        
        # 保存封面图片（当前屏幕截图）
        cover_path = f"{session_dir}/cover.png"
        pygame.image.save(self.screen, cover_path)
        print(f"Cover saved: {cover_path}")
        
        # 保存会话元数据
        meta_path = f"{session_dir}/metadata.json"
        meta_dict = {
            'session_id': self.session_meta.session_id,
            'start_time': self.session_meta.start_time,
            'end_time': self.session_meta.end_time,
            'duration': (self.session_meta.end_time or time.time()) - self.session_meta.start_time,
            'total_events': self.session_meta.total_events,
            'dominant_sound_type': self.session_meta.dominant_sound_type,
            'avg_intensity': self.session_meta.avg_intensity,
            'notes': self.session_meta.notes,
            'sound_events': [{
                'sound_type': e.sound_type.value,
                'intensity': e.intensity,
                'confidence': e.confidence,
                'timestamp': e.timestamp
            } for e in self.sound_events],
            'camera_slices': len(self.camera_slicer.get_slices())
        }
        
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_dict, f, indent=2, ensure_ascii=False)
        print(f"Metadata saved: {meta_path}")
    
    def export_session(self):
        """导出会话到指定目录"""
        if not self.session_meta:
            return
        
        # 创建导出目录
        export_dir = f"exports/{self.session_meta.session_id}"
        os.makedirs(export_dir, exist_ok=True)
        
        # 复制会话文件
        session_dir = f"sessions/{self.session_meta.session_id}"
        if os.path.exists(session_dir):
            import shutil
            for file in os.listdir(session_dir):
                src = os.path.join(session_dir, file)
                dst = os.path.join(export_dir, file)
                shutil.copy2(src, dst)
        
        # 保存图像切片
        slices = self.camera_slicer.get_slices()
        if slices:
            slices_dir = f"{export_dir}/slices"
            os.makedirs(slices_dir, exist_ok=True)
            for i, slice_data in enumerate(slices):
                slice_path = f"{slices_dir}/slice_{i:03d}.png"
                cv2.imwrite(slice_path, slice_data['image'])
        
        print(f"Session exported to: {export_dir}")
        self.session_meta.notes = f"Exported to {export_dir}"
        print(f"Camera {'enabled' if self.camera_enabled else 'disabled'}")
    
    def render(self):
        """渲染界面 - 防闪黑优化版本"""
        # 创建双缓冲表面
        if not hasattr(self, '_render_surface'):
            self._render_surface = pygame.Surface((WIDTH, HEIGHT))
            self._background_surface = pygame.Surface((WIDTH, HEIGHT))
            self._need_background_update = True
            self._last_state = None
        
        # 只在状态改变时重绘背景
        if self._last_state != self.state:
            self._need_background_update = True
            self._last_state = self.state
        
        if self._need_background_update:
            self._background_surface.fill(BLACK)
            # 绘制静态布局框架到背景
            pygame.draw.rect(self._background_surface, GRAY, (0, 0, WIDTH, TOP_PANEL_HEIGHT), 1)
            pygame.draw.rect(self._background_surface, GRAY, (0, TOP_PANEL_HEIGHT, WIDTH, MIDDLE_PANEL_HEIGHT), 1)
            bottom_y = TOP_PANEL_HEIGHT + MIDDLE_PANEL_HEIGHT
            pygame.draw.rect(self._background_surface, GRAY, (0, bottom_y, WIDTH, BOTTOM_PANEL_HEIGHT), 1)
            self._need_background_update = False
        
        # 在渲染表面上绘制所有内容
        self._render_surface.blit(self._background_surface, (0, 0))
        
        # 绘制动态内容到渲染表面
        self._draw_spectrum_to_surface(self._render_surface)
        self._draw_canal_visualization_to_surface(self._render_surface)
        self._draw_image_slices_to_surface(self._render_surface)
        
        # 根据状态绘制状态相关内容
        if self.state == AimState.IDLE:
            self._draw_idle_state_to_surface(self._render_surface)
        elif self.state == AimState.PRE_RECORDING:
            self._draw_pre_recording_state_to_surface(self._render_surface)
        elif self.state == AimState.RECORDING:
            self._draw_recording_state_to_surface(self._render_surface)
        elif self.state == AimState.REVIEW:
            self._draw_review_state_to_surface(self._render_surface)
        
        # 绘制状态和控制信息
        self._draw_status_info_to_surface(self._render_surface)
        self._draw_control_info_to_surface(self._render_surface)
        
        # 一次性将渲染表面复制到屏幕
        self.screen.blit(self._render_surface, (0, 0))
        pygame.display.flip()
    
    def _draw_layout_frames(self):
        """绘制布局框架 - 上中下三行"""
        # 上栏边框（频谱图）
        pygame.draw.rect(self.screen, GRAY, (0, 0, WIDTH, TOP_PANEL_HEIGHT), 1)
        
        # 中栏边框（可视化效果）
        pygame.draw.rect(self.screen, GRAY, (0, TOP_PANEL_HEIGHT, WIDTH, MIDDLE_PANEL_HEIGHT), 1)
        
        # 下栏边框（图像切片）
        bottom_y = TOP_PANEL_HEIGHT + MIDDLE_PANEL_HEIGHT
        pygame.draw.rect(self.screen, GRAY, (0, bottom_y, WIDTH, BOTTOM_PANEL_HEIGHT), 1)
    
    def _draw_idle_state_to_surface(self, surface):
        """绘制空闲状态到指定表面"""
        # 中央提示
        text = "按空格键开始录制"
        text_surface = self.large_font.render(text, True, WHITE)
        text_rect = text_surface.get_rect(center=(WIDTH//2, HEIGHT//2))
        surface.blit(text_surface, text_rect)
    
    def _draw_pre_recording_state_to_surface(self, surface):
        """绘制预录制状态到指定表面"""
        # 预录制提示
        text = "准备录制 - 再次按空格键开始"
        text_surface = self.large_font.render(text, True, YELLOW)
        text_rect = text_surface.get_rect(center=(WIDTH//2, HEIGHT//2))
        surface.blit(text_surface, text_rect)
    
    def _draw_recording_state_to_surface(self, surface):
        """绘制录制状态到指定表面"""
        # 录制指示
        text = "● 录制中 - 按空格键停止"
        text_surface = self.large_font.render(text, True, RED)
        text_rect = text_surface.get_rect(center=(WIDTH//2, 50))
        surface.blit(text_surface, text_rect)
    
    def _draw_review_state_to_surface(self, surface):
        """绘制回看状态到指定表面"""
        # 回看提示
        text = "录制完成 - 按空格键开始新录制"
        text_surface = self.large_font.render(text, True, GREEN)
        text_rect = text_surface.get_rect(center=(WIDTH//2, 50))
        surface.blit(text_surface, text_rect)
    
    def _draw_spectrum_to_surface(self, surface):
        """绘制频谱图到指定表面 - 上栏"""
        if len(self.spectrum_data) == 0:
            return
            
        # 根据spectrum_mode选择显示模式
        if self.spectrum_mode == 1 and hasattr(self, 'spec_image') and self.spec_image is not None:
            # 瀑布图模式 - 显示WaterBook风格的频谱图像
            spec_surface = pygame.surfarray.make_surface(self.spec_image.swapaxes(0, 1))
            spec_surface = pygame.transform.smoothscale(spec_surface, (WIDTH - 20, TOP_PANEL_HEIGHT - 20))
            surface.blit(spec_surface, (10, 10))
        elif self.spectrum_mode == 2 and hasattr(self, 'spec_image') and self.spec_image is not None:
            # 混合模式 - 左侧瀑布图，右侧条形图
            waterfall_width = WIDTH // 2
            spec_surface = pygame.surfarray.make_surface(self.spec_image.swapaxes(0, 1))
            spec_surface = pygame.transform.smoothscale(spec_surface, (waterfall_width - 15, TOP_PANEL_HEIGHT - 20))
            surface.blit(spec_surface, (10, 10))
            # 在右侧绘制条形图
            self._draw_bar_spectrum_to_surface(surface, waterfall_width + 5, 10, waterfall_width - 15, TOP_PANEL_HEIGHT - 20)
        else:
            # 条形图模式（默认）
            self._draw_bar_spectrum_to_surface(surface, 10, 10, WIDTH - 20, TOP_PANEL_HEIGHT - 20)
        
        # 绘制音频电平指示器（WaterBook风格）- 位于上栏底部
        level_rect = pygame.Rect(10, TOP_PANEL_HEIGHT - 30, WIDTH - 20, 16)
        pygame.draw.rect(surface, DARK_GRAY, level_rect, 1)
        if hasattr(self.audio_recorder, 'level'):
            level_width = int((WIDTH - 24) * self.audio_recorder.level)
            pygame.draw.rect(surface, BLUE, (12, TOP_PANEL_HEIGHT - 28, level_width, 12))
        
        # 显示音频参数和模式信息 - 右上角
        gain_text = f"增益: {getattr(self.audio_recorder, 'software_gain', 1.0):.1f}"
        text_surface = self.small_font.render(gain_text, True, WHITE)
        surface.blit(text_surface, (WIDTH - 150, 10))
        
        modes = ['条形图', '瀑布图', '混合模式']
        mode_text = f"模式: {modes[self.spectrum_mode]}"
        mode_surface = self.small_font.render(mode_text, True, WHITE)
        surface.blit(mode_surface, (WIDTH - 150, 25))
        
        # 显示最近检测到的声音事件 - 左上角
        if hasattr(self.audio_recorder, 'sound_events') and self.audio_recorder.sound_events:
            recent_event = self.audio_recorder.sound_events[-1]
            sound_text = f"声音: {recent_event.sound_type.value}"
            sound_surface = self.small_font.render(sound_text, True, GREEN)
            surface.blit(sound_surface, (10, TOP_PANEL_HEIGHT - 60))
            
            intensity_text = f"强度: {recent_event.intensity:.2f}"
            intensity_surface = self.small_font.render(intensity_text, True, GREEN)
            surface.blit(intensity_surface, (10, TOP_PANEL_HEIGHT - 45))
    
    def _draw_canal_visualization_to_surface(self, surface):
        """绘制Canal可视化效果到指定表面 - 融合WaterBook风格的粒子效果"""
        # 创建中栏表面
        middle_surface = pygame.Surface((WIDTH, MIDDLE_PANEL_HEIGHT))
        middle_surface.fill(BLACK)
        
        # 根据最近的声音事件调整可视化
        current_sound_type = None
        current_intensity = 0.0
        
        if hasattr(self.audio_recorder, 'sound_events') and self.audio_recorder.sound_events:
            recent_event = self.audio_recorder.sound_events[-1]
            # 只使用最近5秒内的事件
            if time.time() - recent_event.timestamp < 5.0:
                current_sound_type = recent_event.sound_type
                current_intensity = recent_event.intensity
        
        # 让Canal可视化器渲染到这个表面
        original_screen = self.visualizer.screen
        self.visualizer.screen = middle_surface
        self.visualizer.render()
        self.visualizer.screen = original_screen
        
        # 根据声音类型绘制不同的背景效果
        self._draw_sound_type_background(middle_surface, current_sound_type, current_intensity)
        
        # 将中栏表面绘制到指定表面
        surface.blit(middle_surface, (0, TOP_PANEL_HEIGHT))
        
        # 添加WaterBook风格的粒子效果到指定表面
        self._draw_particle_effects_to_surface(surface)
    
    def _draw_sound_type_background(self, surface, sound_type, intensity):
        """根据声音类型绘制背景效果"""
        if sound_type is None or intensity < 0.1:
            return
        
        # 根据声音类型选择颜色和效果
        if sound_type == SoundType.BOAT:
            # 船：蓝色波纹效果
            color = (0, 100, 255)
            self._draw_ripple_effect(surface, color, intensity)
        elif sound_type == SoundType.WATER:
            # 水声：青色流动效果
            color = (0, 200, 200)
            self._draw_ripple_effect(surface, color, intensity)
        elif sound_type == SoundType.DROP:
            # 水滴：白色闪烁效果
            color = (255, 255, 255)
            self._draw_noise_particles(surface, color, intensity)
        elif sound_type == SoundType.WHISTLE:
            # 汽笛：黄色频谱效果
            self._draw_spectrum_bars(surface, intensity)
        elif sound_type == SoundType.BIRD:
            # 鸟鸣：绿色粒子效果
            color = (100, 255, 100)
            self._draw_noise_particles(surface, color, intensity)
        elif sound_type == SoundType.WIND:
            # 风声：灰色淡化效果
            self._draw_fade_effect(surface, intensity)
        else:
            # 其他声音：默认波纹效果
            color = (150, 150, 150)
            self._draw_ripple_effect(surface, color, intensity)
    
    def _draw_ripple_effect(self, surface, color, intensity):
        """绘制波纹效果"""
        center_x = WIDTH // 2
        center_y = MIDDLE_PANEL_HEIGHT // 2
        
        # 根据强度绘制多个同心圆
        max_radius = int(intensity * 150)  # 减小最大半径
        for i in range(2):  # 减少圆圈数量
            radius = max_radius - i * 40
            if radius > 5:  # 最小半径限制
                alpha = max(30, int(120 * intensity * (1 - i * 0.4)))  # 提高最小透明度
                # 直接在surface上绘制，避免创建新表面
                ripple_color = (*color, alpha)
                # 使用gfxdraw绘制抗锯齿圆圈
                try:
                    import pygame.gfxdraw
                    pygame.gfxdraw.aacircle(surface, center_x, center_y, radius, color)
                    pygame.gfxdraw.aacircle(surface, center_x, center_y, radius - 1, color)
                except ImportError:
                    # 回退到普通圆圈
                    pygame.draw.circle(surface, color, (center_x, center_y), radius, 2)
    
    def _draw_spectrum_bars(self, surface, intensity):
        """绘制频谱条效果"""
        if not hasattr(self, 'spectrum_data') or len(self.spectrum_data) == 0:
            return
        
        bar_count = 32
        bar_width = WIDTH // bar_count
        max_height = int(MIDDLE_PANEL_HEIGHT * 0.8 * intensity)
        
        # 选择频谱数据的子集
        step = len(self.spectrum_data) // bar_count
        selected_spectrum = self.spectrum_data[::step][:bar_count]
        
        if len(selected_spectrum) > 0:
            max_val = np.max(selected_spectrum) if np.max(selected_spectrum) > 0 else 1
            normalized = selected_spectrum / max_val
            
            for i, val in enumerate(normalized):
                bar_height = int(val * max_height)
                # 彩虹色
                hue = (i / bar_count) * 360
                color = pygame.Color(0)
                alpha = min(255, max(50, int(200 * intensity)))
                color.hsva = (hue, 100, 100, 100)
                
                x = i * bar_width
                y = MIDDLE_PANEL_HEIGHT - bar_height  # 修复：使用正确的面板高度
                pygame.draw.rect(surface, color, (x, y, bar_width - 1, bar_height))
    
    def _draw_noise_particles(self, surface, color, intensity):
        """绘制噪音粒子效果"""
        particle_count = min(30, int(intensity * 40))  # 限制粒子数量
        for _ in range(particle_count):
            x = np.random.randint(10, WIDTH - 10)
            y = np.random.randint(10, MIDDLE_PANEL_HEIGHT - 10)
            size = np.random.randint(1, 3)  # 减小粒子大小
            alpha_factor = np.random.uniform(0.4, 0.8)  # 降低透明度变化范围
            
            # 直接绘制圆形，避免创建Surface
            adjusted_color = tuple(min(255, int(c * (0.5 + alpha_factor * intensity))) for c in color)
            pygame.draw.circle(surface, adjusted_color, (x, y), size)
    
    def _draw_fade_effect(self, surface, intensity):
        """绘制淡化效果"""
        fade_alpha = int(50 * intensity)
        fade_surface = pygame.Surface((WIDTH, MIDDLE_PANEL_HEIGHT), pygame.SRCALPHA)
        fade_surface.fill((0, 0, 0, fade_alpha))
        surface.blit(fade_surface, (0, 0))
    
    def _draw_particle_effects_to_surface(self, surface):
        """绘制WaterBook风格的粒子效果"""
        if not hasattr(self, 'particles'):
            self.particles = []
            self.particle_time = 0
            # 预创建粒子表面缓存以减少内存分配
            self.particle_surfaces = {}
        
        self.particle_time += 1
        
        # 根据音频强度和粒子密度生成新粒子
        if hasattr(self.audio_recorder, 'level') and self.audio_recorder.level > 0.1:
            max_particles = min(self.particle_density, 50)  # 限制最大粒子数
            if len(self.particles) < max_particles and self.particle_time % 5 == 0:  # 降低生成频率
                # 根据粒子密度生成粒子
                particle_count = max(1, min(3, int(self.particle_density / 30)))  # 限制单次生成数量
                for _ in range(particle_count):
                    particle = {
                        'x': np.random.randint(50, WIDTH - 50),  # 避免边界
                        'y': np.random.randint(TOP_PANEL_HEIGHT, HEIGHT - BOTTOM_PANEL_HEIGHT),
                        'vx': np.random.uniform(-1.5, 1.5),  # 降低速度
                        'vy': np.random.uniform(-1.5, 1.5),
                        'life': 45,  # 缩短生命周期
                        'max_life': 45,
                        'size': np.random.uniform(2, 4),  # 减小粒子大小
                        'color_base': [(100, 150, 255), (150, 100, 255), (255, 150, 100)][np.random.randint(0, 3)]
                    }
                    self.particles.append(particle)
                    if len(self.particles) >= max_particles:
                        break
        
        # 更新和绘制粒子
        particles_to_remove = []
        for i, particle in enumerate(self.particles):
            particle['x'] += particle['vx']
            particle['y'] += particle['vy']
            particle['life'] -= 1
            
            # 边界检查
            if (particle['x'] < 0 or particle['x'] > WIDTH or
                particle['y'] < TOP_PANEL_HEIGHT or particle['y'] > HEIGHT - BOTTOM_PANEL_HEIGHT or
                particle['life'] <= 0):
                particles_to_remove.append(i)
                continue
            
            # 计算透明度和大小
            life_ratio = particle['life'] / particle['max_life']
            alpha = int(200 * life_ratio)  # 降低最大透明度
            size = max(1, int(particle['size'] * life_ratio))
            
            # 使用缓存的表面或直接绘制圆形
            if size <= 2:
                # 小粒子直接绘制点
                color = (*particle['color_base'], alpha)
                pygame.draw.circle(surface, particle['color_base'], 
                                 (int(particle['x']), int(particle['y'])), size)
            else:
                # 大粒子使用表面
                surface_key = (size, tuple(particle['color_base']))
                if surface_key not in self.particle_surfaces:
                    particle_surface = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
                    color = (*particle['color_base'], alpha)
                    pygame.draw.circle(particle_surface, color, (size, size), size)
                    self.particle_surfaces[surface_key] = particle_surface
                
                # 应用透明度
                particle_surface_copy = self.particle_surfaces[surface_key].copy()
                particle_surface_copy.set_alpha(alpha)
                surface.blit(particle_surface_copy, (int(particle['x'] - size), int(particle['y'] - size)))
        
        # 批量移除过期粒子
        for i in reversed(particles_to_remove):
            del self.particles[i]
        
        # 定期清理表面缓存
        if self.particle_time % 300 == 0:  # 每10秒清理一次
            self.particle_surfaces.clear()
    
    def _draw_camera_preview(self):
        """绘制摄像头预览 - 下栏左侧"""
        bottom_y = TOP_PANEL_HEIGHT + MIDDLE_PANEL_HEIGHT
        
        # 添加明显的背景色来确认底部面板是否显示
        camera_rect = pygame.Rect(0, bottom_y, WIDTH, BOTTOM_PANEL_HEIGHT)
        pygame.draw.rect(self.screen, (50, 50, 100), camera_rect)
        
        if self.camera_enabled and self.camera_slicer.is_active:
            frame = self.camera_slicer.get_current_frame()
            if frame is not None:
                # 调整帧大小以适应预览区域
                frame_height, frame_width = frame.shape[:2]
                target_width = WIDTH - 10
                target_height = BOTTOM_PANEL_HEIGHT - 10
                
                # 保持宽高比
                scale = min(target_width / frame_width, target_height / frame_height)
                new_width = int(frame_width * scale)
                new_height = int(frame_height * scale)
                
                # 使用OpenCV调整大小
                resized_frame = cv2.resize(frame, (new_width, new_height))
                
                # 转换为Pygame表面
                frame_surface = pygame.surfarray.make_surface(resized_frame.swapaxes(0, 1))
                
                # 居中显示
                x = (WIDTH - new_width) // 2
                y = bottom_y + (BOTTOM_PANEL_HEIGHT - new_height) // 2
                self.screen.blit(frame_surface, (x, y))
            else:
                # 显示"无信号"文本
                text = "无摄像头信号"
                text_surface = self.font.render(text, True, GRAY)
                text_rect = text_surface.get_rect(center=(WIDTH//2, bottom_y + BOTTOM_PANEL_HEIGHT//2))
                self.screen.blit(text_surface, text_rect)
        else:
            # 显示"摄像头已禁用"文本
            text = "摄像头已禁用"
            text_surface = self.font.render(text, True, GRAY)
            text_rect = text_surface.get_rect(center=(WIDTH//2, bottom_y + BOTTOM_PANEL_HEIGHT//2))
            self.screen.blit(text_surface, text_rect)
    
    def _draw_image_slices_to_surface(self, surface):
        """绘制图像切片到指定表面 - 占据整个底部区域，使用缓存优化"""
        bottom_y = TOP_PANEL_HEIGHT + MIDDLE_PANEL_HEIGHT
        slice_x = 0  # 从左边开始
        slice_width = IMAGE_SLICE_WIDTH   # 占满整个宽度
        slice_height = IMAGE_SLICE_HEIGHT # 占满底部高度
        
        # 底部面板绘制区域
        
        # 创建或重用切片表面缓存
        if not hasattr(self, '_slice_surface_cache'):
            self._slice_surface_cache = pygame.Surface((slice_width, slice_height))
            self._last_slice_count = -1
            self._slice_needs_update = True
        
        # 获取当前切片数据
        current_slices = []
        if self.camera_enabled and hasattr(self.camera_slicer, 'get_slices'):
            try:
                current_slices = self.camera_slicer.get_slices()[-18:]
            except:
                current_slices = []
        
        # 检查是否需要更新切片表面
        if (len(current_slices) != self._last_slice_count or 
            self._slice_needs_update or 
            not hasattr(self, '_last_slice_update_time') or 
            time.time() - self._last_slice_update_time > 0.5):  # 每0.5秒强制更新一次
            
            self._slice_surface_cache.fill(DARK_GRAY)
            self._render_slice_content(self._slice_surface_cache, current_slices, slice_width, slice_height)
            self._last_slice_count = len(current_slices)
            self._slice_needs_update = False
            self._last_slice_update_time = time.time()
        
        # 将缓存的切片表面绘制到指定表面
        surface.blit(self._slice_surface_cache, (slice_x, bottom_y))
    
    def _get_sound_color(self, sound_type: str, intensity: float) -> Tuple[int, int, int]:
        """根据声音类型和强度获取颜色"""
        # 声音类型颜色映射
        sound_colors = {
            'water': (64, 164, 223),      # 蓝色
            'boat': (255, 140, 0),        # 橙色
            'wind': (144, 238, 144),      # 浅绿色
            'whistle': (255, 255, 0),     # 黄色
            'rustle': (139, 69, 19),      # 棕色
            'silence': (128, 128, 128),   # 灰色
            'unknown': (255, 255, 255)    # 白色
        }
        
        base_color = sound_colors.get(sound_type, sound_colors['unknown'])
        # 根据强度调整颜色亮度
        intensity_factor = min(1.0, max(0.3, intensity))
        return tuple(int(c * intensity_factor) for c in base_color)
    
    def _render_slice_content(self, slice_surface, slices, slice_width, slice_height):
        """渲染切片内容到指定表面"""
        
        # 计算网格布局
        cols = 6
        rows = 3
        margin = 4
        cell_width = (slice_width - margin * (cols + 1)) // cols
        cell_height = (slice_height - margin * (rows + 1)) // rows
        
        # 调试输出（简化）
        if len(slices) == 0:
            print(f"DEBUG: 无图像切片数据 - 摄像头启用: {self.camera_enabled}")
        
        # 添加状态信息
        if self.camera_enabled and hasattr(self.camera_slicer, 'is_active') and self.camera_slicer.is_active:
            camera_type = "前置摄像头" if self.camera_slicer.camera_id == 1 else f"摄像头{self.camera_slicer.camera_id}"
            status_text = f"{camera_type}: 活跃 | 切片: {len(slices)}/18"
            status_color = GREEN
        else:
            status_text = "摄像头: 未启用 - 按 'C' 切换"
            status_color = RED
        
        status_surface = self.small_font.render(status_text, True, status_color)
        slice_surface.blit(status_surface, (10, 10))
        
        # 绘制网格
        for i in range(18):
            row = i // cols
            col = i % cols
            
            x = col * (cell_width + margin) + margin
            y = row * (cell_height + margin) + margin + 40  # 为状态信息留出空间
            
            # 创建单元格矩形
            cell_rect = pygame.Rect(x, y, cell_width, cell_height)
            
            if i < len(slices):
                slice_data = slices[i]
                try:
                    # 获取图像数据
                    image = slice_data.get('image')
                    if image is not None and hasattr(image, 'shape') and image.size > 0:
                        # 检查图像格式
                        if len(image.shape) == 3 and image.shape[2] == 3:
                            # 调整图像大小
                            resized_image = cv2.resize(image, (cell_width, cell_height), 
                                                     interpolation=cv2.INTER_LINEAR)
                            
                            # 正确的颜色转换：BGR -> RGB
                            if image.dtype == np.uint8:
                                image_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
                            else:
                                image_rgb = resized_image
                            
                            # 确保数据类型正确
                            image_rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
                            
                            # 创建pygame表面 - 修复轴交换问题
                            try:
                                image_surface = pygame.surfarray.make_surface(image_rgb.swapaxes(0, 1))
                                slice_surface.blit(image_surface, (x, y))
                            except Exception as surf_error:
                                # 备用方法：使用fromstring
                                h, w = image_rgb.shape[:2]
                                image_surface = pygame.image.fromstring(image_rgb.tobytes(), (w, h), 'RGB')
                                slice_surface.blit(image_surface, (x, y))
                            
                            # 添加音画对应的视觉效果
                            audio_intensity = slice_data.get('audio_intensity', 0.0)
                            sound_type = slice_data.get('sound_type', 'silence')
                            
                            # 根据声音强度添加边框效果
                            if audio_intensity > 0.1:
                                border_width = max(1, int(audio_intensity * 5))
                                border_color = self._get_sound_color(sound_type, audio_intensity)
                                pygame.draw.rect(slice_surface, border_color, 
                                               (x - border_width, y - border_width, 
                                                cell_width + 2*border_width, cell_height + 2*border_width), 
                                               border_width)
                            
                            # 添加声音强度叠加效果
                            if audio_intensity > 0.3:
                                overlay = pygame.Surface((cell_width, cell_height))
                                overlay_color = self._get_sound_color(sound_type, audio_intensity)
                                overlay.fill(overlay_color)
                                overlay.set_alpha(int(audio_intensity * 60))  # 透明度基于强度
                                slice_surface.blit(overlay, (x, y))
                            
                            # 添加时间戳和声音信息
                            timestamp = slice_data.get('timestamp', 0)
                            if sound_type != 'silence':
                                info_text = f"{sound_type[:4]} {audio_intensity:.1f}"
                            else:
                                info_text = f"{timestamp:.1f}s"
                            
                            info_surface = self.small_font.render(info_text, True, WHITE)
                            # 添加文字背景
                            text_bg = pygame.Surface((info_surface.get_width() + 4, info_surface.get_height() + 2))
                            text_bg.fill(BLACK)
                            text_bg.set_alpha(180)
                            slice_surface.blit(text_bg, (x + 2, y + cell_height - 17))
                            slice_surface.blit(info_surface, (x + 4, y + cell_height - 16))
                        else:
                            raise ValueError(f"Invalid image format: {image.shape}")
                    else:
                        raise ValueError("No valid image data")
                        
                except Exception as e:
                    # 绘制错误占位符
                    pygame.draw.rect(slice_surface, RED, cell_rect)
                    error_text = self.small_font.render("ERROR", True, WHITE)
                    text_rect = error_text.get_rect(center=cell_rect.center)
                    slice_surface.blit(error_text, text_rect)
            else:
                # 绘制空占位符
                pygame.draw.rect(slice_surface, (40, 40, 40), cell_rect)
                placeholder_text = self.small_font.render(f"#{i+1}", True, GRAY)
                text_rect = placeholder_text.get_rect(center=cell_rect.center)
                slice_surface.blit(placeholder_text, text_rect)
            
            # 绘制边框
            pygame.draw.rect(slice_surface, WHITE, cell_rect, 1)
    
    def _draw_status_info_to_surface(self, surface):
        """绘制状态信息到指定表面"""
        # 状态信息显示在右上角
        stats_x = WIDTH - 300  # 固定位置在右侧
        stats_y = 10
        
        # 创建半透明背景
        status_bg = pygame.Surface((290, 100))
        status_bg.set_alpha(128)
        status_bg.fill(BLACK)
        surface.blit(status_bg, (stats_x, stats_y))
        
        info_lines = [
            f"状态: {self.state}",
            f"增益: {self.gain:.1f}x",
            f"缩放: {self.zoom:.1f}x",
            f"摄像头: {'开启' if self.camera_enabled else '关闭'}",
            f"声音事件: {len(self.sound_events)}"
        ]
        
        for i, line in enumerate(info_lines):
            text_surface = self.small_font.render(line, True, WHITE)
            surface.blit(text_surface, (stats_x + 10, stats_y + 10 + i * 15))
    
    def _draw_control_info_to_surface(self, surface):
        """绘制控制信息到指定表面 - 左上角"""
        # 控制信息显示在左上角
        control_x = 10
        control_y = 10
        
        # 创建半透明背景
        control_bg = pygame.Surface((200, 160))
        control_bg.set_alpha(128)
        control_bg.fill(BLACK)
        surface.blit(control_bg, (control_x, control_y))
        
        control_lines = [
            "空格: 录制控制",
            "C: 摄像头开关", 
            "↑↓: 调节增益",
            "←→: 调节缩放",
            "1-3: 显示模式",
            "E: 导出会话",
            "R: 返回空闲",
            "ESC: 退出"
        ]
        
        for i, line in enumerate(control_lines):
            text_surface = self.small_font.render(line, True, GRAY)
            surface.blit(text_surface, (control_x + 10, control_y + 10 + i * 18))
    
    def _draw_recording_info(self):
        """绘制录制信息"""
        if not self.session_meta:
            return
            
        # 录制信息显示在右上角下方
        info_x = WIDTH - 300
        info_y = 120
        
        # 创建半透明背景
        info_bg = pygame.Surface((290, 120))
        info_bg.set_alpha(128)
        info_bg.fill(BLACK)
        self.screen.blit(info_bg, (info_x, info_y))
        
        duration = time.time() - self.session_meta.start_time
        
        info_lines = [
            f"录制时长: {duration:.1f}s",
            f"会话ID: {self.session_meta.session_id}",
            f"声音事件: {len(self.sound_events)}",
            f"图像切片: {len(self.camera_slicer.get_slices())}",
            f"增益: {self.gain:.1f}x"
        ]
        
        for i, line in enumerate(info_lines):
            text_surface = self.small_font.render(line, True, WHITE)
            self.screen.blit(text_surface, (info_x + 10, info_y + 10 + i * 20))
    
    def _draw_session_summary(self):
        """绘制会话摘要"""
        if not self.session_meta:
            return
            
        # 会话摘要显示在屏幕中央
        summary_x = WIDTH // 2 - 150
        summary_y = HEIGHT // 2 - 100
        
        # 创建半透明背景
        summary_bg = pygame.Surface((300, 200))
        summary_bg.set_alpha(200)
        summary_bg.fill(BLACK)
        self.screen.blit(summary_bg, (summary_x, summary_y))
        
        # 绘制边框
        pygame.draw.rect(self.screen, WHITE, (summary_x, summary_y, 300, 200), 2)
        
        duration = (self.session_meta.end_time or time.time()) - self.session_meta.start_time
        
        info_lines = [
            f"会话完成",
            f"时长: {duration:.1f}s",
            f"事件数: {self.session_meta.total_events}",
            f"主要声音: {self.session_meta.dominant_sound_type or 'N/A'}",
            f"平均强度: {self.session_meta.avg_intensity:.2f}"
        ]
        
        for i, line in enumerate(info_lines):
            color = GREEN if i == 0 else WHITE
            text_surface = self.small_font.render(line, True, color)
            self.screen.blit(text_surface, (summary_x + 10, summary_y + 20 + i * 25))
    

    
    def cleanup(self):
        """清理资源"""
        self.audio_recorder.stop()
        self.camera_slicer.release()
        pygame.quit()
        print("Cleanup completed")


def main():
    """主函数"""
    try:
        app = CanalEnhancedWidget()
        app.run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()