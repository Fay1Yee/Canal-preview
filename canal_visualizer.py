"""
Canal Visualizer - 运河声音可视化器
实现手绘乐谱风格的声音可视化
"""

import pygame
import numpy as np
import math
import time
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field

# 兼容独立运行：如果无法导入分析器（如缺少librosa等依赖），定义最小替代类型
try:
    from canal_analyzer import SoundEvent, SoundType
except Exception:
    from dataclasses import dataclass as _dc
    from enum import Enum as _Enum

    class SoundType(_Enum):
        WATER = 'water'
        DROP = 'drop'
        BOAT = 'boat'
        WHISTLE = 'whistle'
        BIRD = 'bird'
        WIND = 'wind'

    @_dc
    class DummyFeatures:
        low_energy_ratio: float = 0.0
        mid_energy_ratio: float = 0.0
        high_energy_ratio: float = 0.0
        spectral_centroid: float = 0.0
        spectral_flatness: float = 0.0
        zero_crossing_rate: float = 0.0
        peak_frequency: float = 0.0
        peak_prominence: float = 0.0
        harmonic_score: float = 0.0
        transient_energy: float = 0.0
        rms_energy: float = 0.0
        timestamp: float = 0.0

    @_dc
    class SoundEvent:
        sound_type: SoundType
        intensity: float
        confidence: float
        features: DummyFeatures
        timestamp: float


@dataclass
class VisualElement:
    """可视化元素基类"""
    x: float
    y: float
    timestamp: float
    intensity: float
    sound_type: SoundType
    channel: str = 'left'


@dataclass
class BoatElement(VisualElement):
    """船元素"""
    speed: float = 0.0
    trail_points: List[Tuple[float, float]] = field(default_factory=list)
    angle: float = 0.0
    angular_speed: float = 0.0


@dataclass
class WaveElement(VisualElement):
    """波浪元素"""
    amplitude: float = 0.0
    phase: float = 0.0
    frequency: float = 0.0


@dataclass
class RippleElement(VisualElement):
    """涟漪元素"""
    radius: float = 0.0
    max_radius: float = 0.0
    alpha: float = 255.0
    angle: float = 0.0


@dataclass
class WhistleElement(VisualElement):
    """汽笛元素"""
    arc_radius: float = 0.0
    arc_angle: float = 0.0
    direction: float = 0.0
    angle: float = 0.0


@dataclass
class BirdElement(VisualElement):
    """鸟元素"""
    flight_path: List[Tuple[float, float]] = field(default_factory=list)
    wing_phase: float = 0.0
    angle: float = 0.0


@dataclass
class WindElement(VisualElement):
    """风元素"""
    flow_lines: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class EngineElement(VisualElement):
    """发动机元素"""
    vibration_amplitude: float = 0.0
    vibration_frequency: float = 0.0


@dataclass
class SplashElement(VisualElement):
    """水花元素"""
    droplet_count: int = 0
    max_radius: float = 0.0


@dataclass
class RustleElement(VisualElement):
    """树叶沙沙声元素"""
    leaf_count: int = 0
    sway_amplitude: float = 0.0


@dataclass
class FootstepElement(VisualElement):
    """脚步声元素"""
    step_size: float = 0.0
    dust_particles: int = 0


@dataclass
class RainElement(VisualElement):
    """雨声元素"""
    droplet_density: int = 0
    area: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class ThunderElement(VisualElement):
    """雷声元素"""
    flash_intensity: float = 0.0
    bolt_count: int = 0

@dataclass
class OnomatopoeiaElement(VisualElement):
    """拟声词元素"""
    text: str = ""
    font_size: float = 24.0
    tracking: float = 0.0  # 字距
    rotation: float = 0.0  # 旋转角度
    alpha: int = 255  # 透明度
    echo_level: int = 0  # 回声级别
    start_time: float = 0.0
    duration: float = 2.0
    peak_time: float = 0.1
    is_transient: bool = False  # 瞬态声音


class CanalVisualizer:
    """运河可视化器"""
    
    def __init__(self, width: int = 1200, height: int = 800, create_window: bool = True, screen: Optional[pygame.Surface] = None):
        pygame.init()
        # 支持嵌入模式：当提供screen或指定不创建窗口时，不调用set_mode以避免外部窗口被覆盖
        if screen is not None:
            self.screen = screen
            self.width, self.height = self.screen.get_size()
        elif create_window:
            self.width = width
            self.height = height
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Canal Sound Visualizer - 运河声音可视化")
        else:
            self.width = width
            self.height = height
            # 使用离屏表面，避免改变现有窗口尺寸
            self.screen = pygame.Surface((width, height))
        
        # 颜色定义（手绘风格）
        self.colors = {
            'paper': (250, 248, 240),      # 纸张色
            'ink': (20, 20, 20),           # 墨色
            'water': (100, 150, 200),      # 水色
            'boat': (60, 60, 60),          # 船色
            'bird': (80, 80, 80),          # 鸟色
            'whistle': (120, 120, 120),    # 汽笛色
            'ripple': (150, 150, 150),     # 涟漪色
            'wind': (180, 180, 180),       # 风色
            'time_marker': (200, 200, 200) # 时间标记色
        }
        
        # 布局参数 - 同心圆布局
        self.center_x = self.width // 2
        self.center_y = self.height // 2
        self.frame_margin = 20
        self.frame_radius = min(self.width, self.height) // 2 - self.frame_margin
        # 声道半径（左声道内圈，右声道外圈）
        self.left_channel_radius = int(self.frame_radius * 0.60)
        self.right_channel_radius = int(self.frame_radius * 0.85)
        # 兼容旧字段（用于个别元素的定位，保持语义但不再用于绘制直线）
        self.left_channel_area = height * 0.5
        self.right_channel_area = height * 0.5
        self.left_water_level = self.center_y - (self.frame_radius - self.left_channel_radius)
        self.right_water_level = self.center_y + (self.frame_radius - (self.frame_radius - self.right_channel_radius))
        self.left_sky_level = self.center_y - self.frame_radius + 10
        self.right_sky_level = self.center_y + 10
        self.time_axis_x = width - 50
        self.time_axis_width = 30
        
        # 可视化元素存储
        self.visual_elements = []
        self.time_markers = []  # 时间轴标记
        
        # 节流机制
        self.last_event_time = {'left': 0.0, 'right': 0.0}
        self.min_event_interval = 0.5  # 最小事件间隔（秒）
        
        # 拟声词节流机制
        self.last_onomatopoeia_time = {'left': 0.0, 'right': 0.0}
        self.min_onomatopoeia_interval = 0.8  # 拟声词最小间隔0.8秒
        self.onomatopoeia_intensity_threshold = 0.2  # 拟声词强度阈值
        
        # 声音类型优先级（数值越高优先级越高）
        self.sound_priority = {
            SoundType.WHISTLE: 0.8,  # 汽笛优先级高
            SoundType.BOAT: 0.7,     # 船次之
            SoundType.DROP: 0.6,     # 水滴
            SoundType.BIRD: 0.5,     # 鸟鸣
            SoundType.WATER: 0.4,    # 水声
            SoundType.WIND: 0.3      # 风声
        }
        
        # 加载拟声词词库
        self.onomatopoeia_lexicon = self._load_onomatopoeia_lexicon()
        
        # 背景波浪 - 分别为左右声道
        self.left_background_waves = []
        self.right_background_waves = []
        self._init_background_waves()
        
        # 动画参数
        self.clock = pygame.time.Clock()
        self.running = True
        self.animation_time = 0.0
    
    def _load_onomatopoeia_lexicon(self):
        """加载拟声词词库"""
        import json
        import os
        
        lexicon_path = os.path.join(os.path.dirname(__file__), 'onomato_lexicon.json')
        try:
            with open(lexicon_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"警告：找不到拟声词词库文件 {lexicon_path}")
            return {}
        except json.JSONDecodeError as e:
            print(f"警告：拟声词词库文件格式错误：{e}")
            return {}
    
    def _init_background_waves(self):
        """初始化背景波浪"""
        # 左声道背景波浪 - 非常细腻的波浪
        for i in range(1):  # 只保留一条波浪
            wave = {
                'phase': 0,
                'amplitude': 1.5,  # 很小的振幅
                'frequency': 0.008,  # 很低的频率
                'speed': 0.2,  # 很慢的速度
                'y_offset': self.left_water_level
            }
            self.left_background_waves.append(wave)
        
        # 右声道背景波浪 - 非常细腻的波浪
        for i in range(1):  # 只保留一条波浪
            wave = {
                'phase': math.pi,  # 相位偏移
                'amplitude': 1.5,  # 很小的振幅
                'frequency': 0.008,  # 很低的频率
                'speed': 0.2,  # 很慢的速度
                'y_offset': self.right_water_level
            }
            self.right_background_waves.append(wave)
    
    def add_sound_event(self, event: SoundEvent, channel: str = 'left'):
        """添加声音事件到可视化"""
        current_time = time.time()
        
        # 节流机制 - 限制事件频率
        if current_time - self.last_event_time[channel] < self.min_event_interval:
            return
        
        self.last_event_time[channel] = current_time
        
        # 根据表格规范添加声音可视化元素
        if event.sound_type == SoundType.WATER:
            self._add_water_wave(event, current_time, channel)
            self._add_onomatopoeia(event, current_time, channel)
        elif event.sound_type == SoundType.DROP:
            self._add_ripple(event, current_time, channel)
            self._add_onomatopoeia(event, current_time, channel)
        elif event.sound_type == SoundType.BOAT:
            self._add_boat(event, current_time, channel)
            self._add_onomatopoeia(event, current_time, channel)
        elif event.sound_type == SoundType.WHISTLE:
            self._add_whistle(event, current_time, channel)
            self._add_onomatopoeia(event, current_time, channel)
        elif event.sound_type == SoundType.BIRD:
            self._add_bird(event, current_time, channel)
            self._add_onomatopoeia(event, current_time, channel)
        elif event.sound_type == SoundType.WIND:
            self._add_wind(event, current_time, channel)
            self._add_onomatopoeia(event, current_time, channel)
        
        # 添加时间轴标记
        self._add_time_marker(event, current_time, channel)
    
    def _should_generate_onomatopoeia(self, event: SoundEvent, channel: str) -> bool:
        """检查是否应该生成拟声词"""
        current_time = time.time()
        
        # 1. 检查时间间隔
        if current_time - self.last_onomatopoeia_time[channel] < self.min_onomatopoeia_interval:
            return False
        
        # 2. 检查强度阈值
        if event.intensity < self.onomatopoeia_intensity_threshold:
            return False
        
        # 3. 检查声音类型优先级
        priority = self.sound_priority.get(event.sound_type, 0.0)
        if priority < 0.4:  # 低优先级声音类型
            # 需要更高的强度才能生成拟声词
            if event.intensity < 0.3:
                return False
        
        # 4. 随机过滤（基于优先级）
        import random
        if random.random() > priority:
            return False
        
        # 5. 更新最后生成时间
        self.last_onomatopoeia_time[channel] = current_time
        return True
    
    def _add_onomatopoeia(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加拟声词元素"""
        import random
        
        # 检查是否应该生成拟声词
        if not self._should_generate_onomatopoeia(event, channel):
            return
        
        # 获取拟声词
        sound_type_name = event.sound_type.value
        if sound_type_name not in self.onomatopoeia_lexicon:
            return
        
        # 根据强度选择合适的拟声词类别
        if event.intensity > 0.7:  # 强音
            category = "strong"
        elif event.intensity < 0.3:  # 弱音
            category = "weak"
        else:  # 正常音
            category = "normal"
        
        # 获取对应类别的拟声词列表
        onomatopoeia_list = self.onomatopoeia_lexicon[sound_type_name].get(category, 
                                                                          self.onomatopoeia_lexicon[sound_type_name].get("normal", []))
        
        if not onomatopoeia_list:
            return
        
        text = random.choice(onomatopoeia_list)
        
        # 根据声道调整位置
        if channel == 'left':
            x = self.width - 100
            y = self.left_water_level - 20
        else:  # right channel
            x = self.width - 100
            y = self.right_water_level - 20
        
        # 计算字体大小（强度→字号）
        base_size = 20
        k = 30  # 缩放系数
        font_size = base_size + k * event.intensity
        
        # 计算字距（高频含量→字距）
        tracking = 0.0
        if hasattr(event, 'high_freq_ratio'):
            tracking = event.high_freq_ratio * 5.0  # 高频多→字距略放
        
        # 计算旋转角度
        rotation = 0.0
        if event.sound_type == SoundType.WIND:
            rotation = random.uniform(-8, 8)  # 风：倾斜5-8度
        
        # 计算透明度（远近→透明度）
        alpha = int(200 + event.intensity * 55)  # 200-255
        
        # 创建拟声词元素
        duration = 2.0 + event.intensity * 2.0  # 缩短持续时间 2-4秒，减少重叠
        onomatopoeia = OnomatopoeiaElement(
            x=x, y=y, timestamp=current_time, intensity=event.intensity,
            sound_type=event.sound_type, text=text, font_size=font_size,
            tracking=tracking, rotation=rotation, alpha=alpha,
            start_time=current_time, duration=duration,
            is_transient=event.sound_type in [SoundType.DROP, SoundType.WHISTLE]
        )
        
        self.visual_elements.append(onomatopoeia)
        
        # 添加回声效果（汽笛等）
        if event.sound_type == SoundType.WHISTLE and event.intensity > 0.5:
            self._add_echo_onomatopoeia(onomatopoeia, current_time)
    
    def _add_echo_onomatopoeia(self, original: OnomatopoeiaElement, current_time: float):
        """添加回声拟声词"""
        # 一次回声
        echo1 = OnomatopoeiaElement(
            x=original.x - 50, y=original.y + 10, timestamp=current_time + 0.3,
            intensity=original.intensity * 0.6, sound_type=original.sound_type,
            text=f"({original.text})", font_size=original.font_size * 0.85,
            tracking=original.tracking, rotation=original.rotation,
            alpha=int(original.alpha * 0.6), echo_level=1,
            start_time=current_time + 0.3, is_transient=original.is_transient
        )
        self.visual_elements.append(echo1)
        
        # 二次回声
        if original.intensity > 0.7:
            echo2 = OnomatopoeiaElement(
                x=original.x - 100, y=original.y + 20, timestamp=current_time + 0.6,
                intensity=original.intensity * 0.36, sound_type=original.sound_type,
                text=f"（{original.text}）", font_size=original.font_size * 0.72,
                tracking=original.tracking, rotation=original.rotation,
                alpha=int(original.alpha * 0.36), echo_level=2,
                start_time=current_time + 0.6, is_transient=original.is_transient
            )
            self.visual_elements.append(echo2)
    
    def _add_boat(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加船元素 - 船体轮廓+尾迹弧线，贴近水面横向滑行"""
        # 圆形轨道参数
        base_radius = self.left_channel_radius if channel == 'left' else self.right_channel_radius
        angle = np.random.uniform(0, 2 * math.pi)
        angular_speed = (0.2 + event.intensity * 0.6) * (1 if np.random.rand() > 0.5 else -1)
        boat_x = self.center_x + base_radius * math.cos(angle)
        boat_y = self.center_y + base_radius * math.sin(angle)
        
        # 线速度（用于尾迹衰减等）
        speed = abs(angular_speed) * base_radius
        
        boat = BoatElement(
            x=boat_x,
            y=boat_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            speed=speed,
            trail_points=[],
            channel=channel,
            angle=angle,
            angular_speed=angular_speed
        )
        
        self.visual_elements.append(boat)
    
    def _add_water_wave(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加水波元素"""
        # 同心圆布局下，y用于兼容，不参与绘制基线
        if channel == 'left':
            wave_y = self.center_y
        else:
            wave_y = self.center_y
        
        wave = WaveElement(
            x=0,  # 全屏宽度
            y=wave_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            amplitude=8 + event.intensity * 15,  # 更小的振幅
            phase=0.0,
            frequency=0.02 + event.intensity * 0.05,  # 更低的频率
            channel=channel
        )
        
        self.visual_elements.append(wave)
    
    def _add_ripple(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加涟漪元素"""
        # 涟漪沿轨道周向随机分布
        base_radius = self.left_channel_radius if channel == 'left' else self.right_channel_radius
        angle = np.random.uniform(0, 2 * math.pi)
        ripple_x = self.center_x + base_radius * math.cos(angle)
        ripple_y = self.center_y + base_radius * math.sin(angle)
        
        ripple = RippleElement(
            x=ripple_x,
            y=ripple_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            radius=0.0,
            max_radius=20 + event.intensity * 40,  # 与圆环宽度匹配
            alpha=255.0,
            channel=channel,
            angle=angle
        )
        
        self.visual_elements.append(ripple)
    
    def _add_whistle(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加汽笛元素"""
        # 汽笛从岸边发出 - 增强可见性
        base_radius = self.left_channel_radius if channel == 'left' else self.right_channel_radius
        angle = np.random.uniform(0, 2 * math.pi)
        whistle_x = self.center_x + base_radius * math.cos(angle)
        whistle_y = self.center_y + base_radius * math.sin(angle)
        
        # 增强汽笛参数
        arc_radius = 20 + event.intensity * 40  # 增大初始半径
        arc_angle = math.pi / 3  # 60度角度
        direction = np.random.uniform(-math.pi/4, math.pi/4)
        
        whistle = WhistleElement(
            x=whistle_x,
            y=whistle_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            arc_radius=arc_radius,
            arc_angle=arc_angle,
            direction=direction,
            channel=channel,
            angle=angle
        )
        
        self.visual_elements.append(whistle)
    
    def _add_bird(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加鸟元素"""
        # 鸟在天空中飞行 - 增强可见性
        base_radius = self.left_channel_radius if channel == 'left' else self.right_channel_radius
        angle = np.random.uniform(0, 2 * math.pi)
        start_x = self.center_x + base_radius * math.cos(angle)
        start_y = self.center_y + base_radius * math.sin(angle)
        
        # 增强鸟的参数
        wing_phase = np.random.uniform(0, 2 * math.pi)
        
        bird = BirdElement(
            x=start_x,
            y=start_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            flight_path=[(start_x, start_y)],
            wing_phase=wing_phase,
            channel=channel,
            angle=angle
        )
        
        self.visual_elements.append(bird)
    
    def _add_wind(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加风元素"""
        wind = WindElement(
            x=0,
            y=0,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            flow_lines=[]
        )
        
        # 生成风的流线 - 增强可见性
        line_count = 10 + int(event.intensity * 6)  # 根据强度增加线条数量
        for i in range(line_count):
            start_x = np.random.uniform(0, self.width)
            if channel == 'left':
                start_y = np.random.uniform(0, self.left_water_level)
            else:  # right channel
                start_y = np.random.uniform(self.right_sky_level, self.height)
            
            # 增大风的流动范围
            end_x = start_x + np.random.uniform(-80, 80)
            end_y = start_y + np.random.uniform(-40, 40)
            wind.flow_lines.append((start_x, start_y, end_x, end_y))
        
        self.visual_elements.append(wind)
    
    def _add_engine(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加发动机元素"""
        # 发动机位置在水面附近
        if channel == 'left':
            engine_y = self.left_water_level - 5
        else:  # right channel
            engine_y = self.right_water_level - 5
        
        engine = EngineElement(
            x=self.width - 30,
            y=engine_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            vibration_amplitude=5 + event.intensity * 15,
            vibration_frequency=0.1 + event.intensity * 0.2
        )
        
        self.visual_elements.append(engine)
    
    def _add_splash(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加水花元素"""
        # 水花位置随机在水面上
        splash_x = np.random.uniform(100, self.width - 100)
        if channel == 'left':
            splash_y = self.left_water_level + np.random.uniform(-10, 10)
        else:  # right channel
            splash_y = self.right_water_level + np.random.uniform(-10, 10)
        
        splash = SplashElement(
            x=splash_x,
            y=splash_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            droplet_count=int(5 + event.intensity * 15),
            max_radius=20 + event.intensity * 40
        )
        
        self.visual_elements.append(splash)
    
    def _add_rustle(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加树叶沙沙声元素"""
        # 沙沙声在岸边
        if channel == 'left':
            rustle_y = self.left_water_level - 30
        else:  # right channel
            rustle_y = self.right_water_level - 30
        
        rustle = RustleElement(
            x=np.random.uniform(50, 200),
            y=rustle_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            leaf_count=int(3 + event.intensity * 8),
            sway_amplitude=10 + event.intensity * 20
        )
        
        self.visual_elements.append(rustle)
    
    def _add_footstep(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加脚步声元素"""
        # 脚步声在岸边
        if channel == 'left':
            footstep_y = self.left_water_level + 20
        else:  # right channel
            footstep_y = self.right_water_level + 20
        
        footstep = FootstepElement(
            x=np.random.uniform(100, self.width - 100),
            y=footstep_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            step_size=20 + event.intensity * 30,
            dust_particles=int(3 + event.intensity * 7)
        )
        
        self.visual_elements.append(footstep)
    
    def _add_rain(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加雨声元素"""
        # 雨滴覆盖整个区域
        if channel == 'left':
            rain_area = (0, 0, self.width, self.left_water_level)
        else:  # right channel
            rain_area = (0, self.right_sky_level, self.width, self.height - self.right_sky_level)
        
        rain = RainElement(
            x=0,
            y=0,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            droplet_density=int(20 + event.intensity * 50),
            area=rain_area
        )
        
        self.visual_elements.append(rain)
    
    def _add_thunder(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加雷声元素"""
        # 雷声在天空中
        if channel == 'left':
            thunder_y = self.left_sky_level - 20
        else:  # right channel
            thunder_y = self.right_sky_level - 20
        
        thunder = ThunderElement(
            x=np.random.uniform(100, self.width - 100),
            y=thunder_y,
            timestamp=current_time,
            intensity=event.intensity,
            sound_type=event.sound_type,
            flash_intensity=0.5 + event.intensity * 0.5,
            bolt_count=int(1 + event.intensity * 3)
        )
        
        self.visual_elements.append(thunder)
    
    def _add_time_marker(self, event: SoundEvent, current_time: float, channel: str = 'left'):
        """添加时间轴标记"""
        # 根据声道设置标记位置
        if channel == 'left':
            marker_y = self.left_water_level + 20
        else:  # right channel
            marker_y = self.right_water_level + 20
        
        marker = {
            'y': marker_y,
            'timestamp': current_time,
            'sound_type': event.sound_type,
            'intensity': event.intensity,
            'channel': channel
        }
        self.time_markers.append(marker)
    
    def update(self, dt: float):
        """更新动画"""
        self.animation_time += dt
        
        # 更新背景波浪
        for wave in self.left_background_waves:
            wave['phase'] += wave['speed'] * dt
        for wave in self.right_background_waves:
            wave['phase'] += wave['speed'] * dt
        
        # 更新可视化元素
        elements_to_remove = []
        
        for element in self.visual_elements:
            age = time.time() - element.timestamp
            
            if isinstance(element, BoatElement):
                self._update_boat(element, dt, age)
                if age > 10.0:  # 10秒后移除
                    elements_to_remove.append(element)
            
            elif isinstance(element, WaveElement):
                self._update_wave(element, dt, age)
                if age > 5.0:
                    elements_to_remove.append(element)
            
            elif isinstance(element, RippleElement):
                self._update_ripple(element, dt, age)
                if element.radius >= element.max_radius or age > 3.0:
                    elements_to_remove.append(element)
            
            elif isinstance(element, WhistleElement):
                self._update_whistle(element, dt, age)
                if age > 4.0:
                    elements_to_remove.append(element)
            
            elif isinstance(element, BirdElement):
                self._update_bird(element, dt, age)
                if age > 8.0:
                    elements_to_remove.append(element)
            
            elif isinstance(element, WindElement):
                self._update_wind(element, dt, age)
                if age > 6.0:
                    elements_to_remove.append(element)
        
        # 移除过期元素
        for element in elements_to_remove:
            self.visual_elements.remove(element)
        
        # 更新时间轴标记
        self._update_time_markers(dt)
    
    def _update_boat(self, boat: BoatElement, dt: float, age: float):
        """更新船动画（围绕轨道角速度运动）"""
        base_radius = self.left_channel_radius if boat.channel == 'left' else self.right_channel_radius
        boat.angle += boat.angular_speed * dt
        boat.x = self.center_x + base_radius * math.cos(boat.angle)
        boat.y = self.center_y + base_radius * math.sin(boat.angle)
        
        # 尾迹沿切线方向产生轻微偏移
        tangent_angle = boat.angle + math.pi / 2
        if len(boat.trail_points) < 10:
            tx = boat.x - 10 * math.cos(tangent_angle)
            ty = boat.y - 10 * math.sin(tangent_angle)
            boat.trail_points.append((tx, ty))
        for i, (x, y) in enumerate(boat.trail_points):
            boat.trail_points[i] = (x * 0.99 + boat.x * 0.01, y * 0.99 + boat.y * 0.01)
    
    def _update_wave(self, wave: WaveElement, dt: float, age: float):
        """更新波浪动画"""
        wave.phase += wave.frequency * dt * 100
    
    def _update_ripple(self, ripple: RippleElement, dt: float, age: float):
        """更新涟漪动画"""
        # 涟漪扩散（在圆环宽度范围内）
        ripple.radius += 25 * dt
        
        # 透明度衰减
        progress = ripple.radius / ripple.max_radius
        ripple.alpha = 255 * (1.0 - progress)
    
    def _update_whistle(self, whistle: WhistleElement, dt: float, age: float):
        """更新汽笛动画"""
        # 声波弧线扩散
        whistle.arc_radius += 50 * dt
        whistle.arc_angle += 0.5 * dt
        # 沿轨道轻微推进
        base_radius = self.left_channel_radius if whistle.channel == 'left' else self.right_channel_radius
        whistle.angle += 0.2 * dt
        whistle.x = self.center_x + base_radius * math.cos(whistle.angle)
        whistle.y = self.center_y + base_radius * math.sin(whistle.angle)
    
    def _update_bird(self, bird: BirdElement, dt: float, age: float):
        """更新鸟动画（沿轨道飞行）"""
        base_radius = self.left_channel_radius if bird.channel == 'left' else self.right_channel_radius
        bird.angle += 0.6 * dt
        bird.x = self.center_x + base_radius * math.cos(bird.angle)
        bird.y = self.center_y + base_radius * math.sin(bird.angle)
        bird.wing_phase += 10 * dt
        
        bird.flight_path.append((bird.x, bird.y))
        if len(bird.flight_path) > 50:
            bird.flight_path.pop(0)
    
    def _update_wind(self, wind: WindElement, dt: float, age: float):
        """更新风动画"""
        # 风的流线轻微摆动
        for i, (start_x, start_y, end_x, end_y) in enumerate(wind.flow_lines):
            new_end_x = end_x + math.sin(age * 2 + i) * 5 * dt
            new_end_y = end_y + math.cos(age * 1.5 + i) * 3 * dt
            wind.flow_lines[i] = (start_x, start_y, new_end_x, new_end_y)
    
    def _update_time_markers(self, dt: float):
        """更新时间轴标记"""
        current_time = time.time()
        markers_to_remove = []
        
        for marker in self.time_markers:
            age = current_time - marker['timestamp']
            marker['y'] = self.height - 50 - age * 20  # 向上移动
            
            if marker['y'] < 50:  # 超出屏幕
                markers_to_remove.append(marker)
        
        for marker in markers_to_remove:
            self.time_markers.remove(marker)
    
    def render(self):
        """渲染画面"""
        # 清空屏幕（纸张色）
        self.screen.fill(self.colors['paper'])
        
        # 在离屏表面上绘制，然后应用圆形遮罩
        content_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        original_screen = self.screen
        self.screen = content_surface
        
        # 圆形内的背景与元素
        self._render_water_lines()
        # 取消直线分隔，改为圆形框
        # 绘制可视化元素
        for element in self.visual_elements:
            if isinstance(element, WaveElement):
                self._render_wave(element)
            elif isinstance(element, RippleElement):
                self._render_ripple(element)
            elif isinstance(element, BoatElement):
                self._render_boat(element)
            elif isinstance(element, WhistleElement):
                self._render_whistle(element)
            elif isinstance(element, BirdElement):
                self._render_bird(element)
            elif isinstance(element, WindElement):
                self._render_wind(element)
            elif isinstance(element, OnomatopoeiaElement):
                self._render_onomatopoeia(element)
        # 时间轴照常绘制，会被遮罩裁剪
        self._render_time_axis()
        
        # 恢复原始屏幕引用
        self.screen = original_screen
        
        # 构建圆形遮罩（白色圆内，外部为黑），用于相乘裁剪
        mask_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        mask_surface.fill((0, 0, 0, 0))
        pygame.draw.circle(mask_surface, (255, 255, 255, 255), (self.center_x, self.center_y), self.frame_radius)
        
        # 将内容与遮罩相乘
        masked_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        masked_surface.blit(content_surface, (0, 0))
        masked_surface.blit(mask_surface, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        
        # 绘制被遮罩的内容
        self.screen.blit(masked_surface, (0, 0))
        
        # 绘制圆形边框
        pygame.draw.circle(self.screen, self.colors['ink'], (self.center_x, self.center_y), self.frame_radius, 2)
        
        # 更新显示
        pygame.display.flip()
    
    def _render_background_waves(self):
        """绘制背景波浪"""
        # 使用非常淡的颜色和细腻的线条
        wave_color = (200, 210, 220)  # 非常淡的蓝灰色
        
        # 左声道背景波浪
        for wave in self.left_background_waves:
            points = []
            for x in range(0, self.width, 2):  # 适中的密度
                y = wave['y_offset'] + wave['amplitude'] * math.sin(x * wave['frequency'] + wave['phase'])
                points.append((x, y))
            
            if len(points) > 1:
                # 使用抗锯齿线条，非常细
                pygame.draw.aalines(self.screen, wave_color, False, points, 1)
        
        # 右声道背景波浪
        for wave in self.right_background_waves:
            points = []
            for x in range(0, self.width, 2):  # 适中的密度
                y = wave['y_offset'] + wave['amplitude'] * math.sin(x * wave['frequency'] + wave['phase'])
                points.append((x, y))
            
            if len(points) > 1:
                # 使用抗锯齿线条，非常细
                pygame.draw.aalines(self.screen, wave_color, False, points, 1)
    
    def _render_water_lines(self):
        """绘制水面线（同心圆）"""
        pygame.draw.circle(self.screen, self.colors['water'], (self.center_x, self.center_y), self.left_channel_radius, 2)
        pygame.draw.circle(self.screen, self.colors['water'], (self.center_x, self.center_y), self.right_channel_radius, 2)
    
    def _render_channel_separator(self):
        """绘制声道分隔线（改为无直线分隔，保留占位）"""
        pass
    
    def _render_boat(self, boat: BoatElement):
        """绘制船 - 美观的船体设计（乌篷船风格）"""
        # 绘制船体 - 曲线船舷
        boat_points = [
            (boat.x - 15, boat.y + 3),      # 船头底部
            (boat.x - 12, boat.y - 2),      # 船头中部
            (boat.x - 8, boat.y - 4),       # 船头顶部
            (boat.x - 2, boat.y - 3),       # 船身中部
            (boat.x + 2, boat.y - 2),       # 船身中部
            (boat.x + 8, boat.y - 1),       # 船尾上部
            (boat.x + 12, boat.y + 1),      # 船尾中部
            (boat.x + 15, boat.y + 3),      # 船尾底部
            (boat.x + 12, boat.y + 5),      # 船尾底部
            (boat.x - 12, boat.y + 5),      # 船头底部
        ]
        pygame.draw.polygon(self.screen, self.colors['boat'], boat_points, 2)
        
        # 绘制弧形篷顶
        canopy_points = [
            (boat.x - 8, boat.y - 4),       # 篷前
            (boat.x - 2, boat.y - 6),       # 篷顶
            (boat.x + 2, boat.y - 5),       # 篷后
            (boat.x + 8, boat.y - 1),       # 篷尾
        ]
        pygame.draw.lines(self.screen, self.colors['boat'], False, canopy_points, 2)
        
        # 绘制船头尖角
        bow_points = [
            (boat.x - 15, boat.y + 3),      # 船头底部
            (boat.x - 12, boat.y - 2),      # 船头中部
            (boat.x - 8, boat.y - 4),       # 船头顶部
        ]
        pygame.draw.lines(self.screen, self.colors['boat'], False, bow_points, 2)
        
        # 绘制沿切线方向的尾部涟漪
        tangent_angle = boat.angle + math.pi / 2
        for i in range(3):
            arc_radius = 6 + i * 4
            cx = boat.x + 14 * math.cos(tangent_angle)
            cy = boat.y + 14 * math.sin(tangent_angle)
            start = tangent_angle - math.radians(20)
            end = tangent_angle + math.radians(20)
            points = []
            for a in np.linspace(start, end, 12):
                x = cx + arc_radius * math.cos(a)
                y = cy + arc_radius * math.sin(a)
                points.append((x, y))
            if len(points) > 1:
                pygame.draw.lines(self.screen, self.colors['water'], False, points, 1)
    
    def _render_wave(self, wave: WaveElement):
        """绘制水波（沿同心圆轨道）"""
        # 基础半径按声道选择
        base_radius = self.left_channel_radius if wave.channel == 'left' else self.right_channel_radius
        points = []
        # 以角度为自变量，沿圆周采样
        for deg in range(0, 360, 2):
            rad = math.radians(deg)
            # 在半径上叠加细小起伏
            radius = base_radius + wave.amplitude * math.sin(deg * wave.frequency + wave.phase)
            x = self.center_x + radius * math.cos(rad)
            y = self.center_y + radius * math.sin(rad)
            points.append((x, y))
        if len(points) > 1:
            pygame.draw.aalines(self.screen, self.colors['water'], True, points, 1)
    
    def _render_ripple(self, ripple: RippleElement):
        """绘制涟漪"""
        if ripple.radius > 0:
            # 多层同心细圈
            for i in range(3):
                radius = ripple.radius - i * 4
                if radius > 0:
                    alpha = 180 - i * 50
                    color = (*self.colors['ripple'], max(0, alpha))
                    ripple_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
                    pygame.draw.circle(ripple_surface, color, (int(ripple.x), int(ripple.y)), int(radius), 1)
                    self.screen.blit(ripple_surface, (0, 0))
    
    def _render_whistle(self, whistle: WhistleElement):
        """绘制汽笛声波 - 声波弧（从左/船头向外张开）"""
        if whistle.arc_radius > 0:
            # 绘制声波弧，从左/船头向外张开
            for i in range(6):  # 增加弧线数量
                radius = whistle.arc_radius + i * 20  # 增大间距
                
                # 声波弧的角度范围（向外张开）
                start_angle = whistle.direction - whistle.arc_angle / 2
                end_angle = whistle.direction + whistle.arc_angle / 2
                
                # 计算弧形上的点
                points = []
                for angle in range(int(math.degrees(start_angle)), int(math.degrees(end_angle)), 2):
                    rad = math.radians(angle)
                    x = whistle.x + radius * math.cos(rad)
                    y = whistle.y + radius * math.sin(rad)
                    points.append((x, y))
                
                if len(points) > 1:
                    # 使用更粗的线条，增强可见性
                    thickness = max(1, 3 - i)  # 内圈粗，外圈细
                    pygame.draw.lines(self.screen, self.colors['whistle'], False, points, thickness)
    
    def _render_bird(self, bird: BirdElement):
        """绘制鸟 - "飞鸟 V"简笔"""
        # 绘制飞鸟V形，增强可见性
        wing_offset = math.sin(bird.wing_phase) * 5  # 增大翅膀摆动
        bird_points = [
            (bird.x, bird.y),  # 鸟头
            (bird.x - 12, bird.y - 8 - wing_offset),  # 左翅膀（增大）
            (bird.x - 12, bird.y + 8 + wing_offset)   # 右翅膀（增大）
        ]
        # 使用更粗的线条
        pygame.draw.lines(self.screen, self.colors['bird'], False, bird_points, 3)
        
        # 添加飞行轨迹
        if len(bird.flight_path) > 1:
            pygame.draw.lines(self.screen, self.colors['bird'], False, bird.flight_path, 1)
    
    def _render_wind(self, wind: WindElement):
        """绘制风 - 轻薄噪纹/细波，全局淡化覆盖"""
        # 在各轨道附近绘制切向线段
        alpha = int(60 + wind.intensity * 100)
        color = (*self.colors['wind'], alpha)
        wind_surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        for i in range(60):
            ch = 'left' if i % 2 == 0 else 'right'
            base_radius = self.left_channel_radius if ch == 'left' else self.right_channel_radius
            angle = np.random.uniform(0, 2 * math.pi)
            cx = self.center_x + base_radius * math.cos(angle)
            cy = self.center_y + base_radius * math.sin(angle)
            tangent = angle + math.pi / 2
            p1 = (cx - 10 * math.cos(tangent), cy - 10 * math.sin(tangent))
            p2 = (cx + 10 * math.cos(tangent), cy + 10 * math.sin(tangent))
            pygame.draw.line(wind_surface, color, p1, p2, 1)
        self.screen.blit(wind_surface, (0, 0))
    
    def _render_onomatopoeia(self, onomatopoeia: OnomatopoeiaElement):
        """绘制拟声词 - 黑底白字形式，支持流动动画"""
        current_time = time.time()
        elapsed = current_time - onomatopoeia.start_time
        
        # 计算动画效果
        if elapsed > onomatopoeia.duration:
            return  # 超时，不渲染
        
        # 计算流动位置 - 从右向左移动，减慢速度
        flow_progress = elapsed / onomatopoeia.duration
        flow_x = onomatopoeia.x - (flow_progress * self.width * 0.3)  # 减慢流动距离
        
        # 根据声音类型调整运动轨迹
        if onomatopoeia.sound_type == SoundType.WATER:
            # 水声：沿波浪线运动
            wave_offset = math.sin(flow_progress * math.pi * 4) * 10
            flow_y = onomatopoeia.y + wave_offset
        elif onomatopoeia.sound_type == SoundType.BOAT:
            # 船声：沿尾迹弧线运动
            arc_offset = math.sin(flow_progress * math.pi * 2) * 15
            flow_y = onomatopoeia.y + arc_offset
        elif onomatopoeia.sound_type == SoundType.WHISTLE:
            # 汽笛：沿声波弧向外扩散
            arc_radius = flow_progress * 50
            arc_angle = flow_progress * math.pi / 2
            flow_x = onomatopoeia.x + arc_radius * math.cos(arc_angle)
            flow_y = onomatopoeia.y + arc_radius * math.sin(arc_angle)
        elif onomatopoeia.sound_type == SoundType.BIRD:
            # 鸟声：V形飞行路径
            v_offset = math.sin(flow_progress * math.pi * 3) * 20
            flow_y = onomatopoeia.y + v_offset
        elif onomatopoeia.sound_type == SoundType.WIND:
            # 风声：随风飘动
            wind_offset = math.sin(flow_progress * math.pi * 6) * 8
            flow_y = onomatopoeia.y + wind_offset
        else:
            flow_y = onomatopoeia.y
        
        # 瞬态声音的峰值放大效果
        if onomatopoeia.is_transient and elapsed < onomatopoeia.peak_time:
            # 强瞬态瞬时放大1.2-1.6倍
            peak_scale = 1.2 + (onomatopoeia.intensity * 0.4)  # 1.2-1.6
            current_font_size = onomatopoeia.font_size * peak_scale
        else:
            # 正常衰减
            fade_factor = max(0.3, 1.0 - (elapsed / onomatopoeia.duration))
            current_font_size = onomatopoeia.font_size * fade_factor
        
        # 创建字体 - 使用更大的字体
        font = pygame.font.Font(None, int(current_font_size * 1.5))  # 增大字体
        
        # 计算透明度 - 提高最低透明度
        alpha = int(onomatopoeia.alpha * max(0.5, 1.0 - (elapsed / onomatopoeia.duration)))
        
        # 渲染文字（黑底白字，增强对比度）
        text_color = (255, 255, 255, alpha)  # 白色文字
        outline_color = (0, 0, 0, alpha)     # 黑色描边
        
        # 计算位置（考虑字距）
        x_offset = 0
        for i, char in enumerate(onomatopoeia.text):
            # 渲染字符
            char_surface = font.render(char, True, text_color)
            
            # 添加黑色描边效果（增强可见性）
            for dx in [-2, -1, 1, 2]:
                for dy in [-2, -1, 1, 2]:
                    outline_surface = font.render(char, True, outline_color)
                    self.screen.blit(outline_surface, (flow_x + x_offset + dx, flow_y + dy))
            
            # 渲染主文字
            self.screen.blit(char_surface, (flow_x + x_offset, flow_y))
            x_offset += char_surface.get_width() + onomatopoeia.tracking
        
        # 添加背景框（增强可见性）
        if alpha > 150:
            # 计算文字总宽度
            total_width = x_offset
            text_height = font.get_height()
            
            # 绘制半透明背景框
            bg_rect = pygame.Rect(flow_x - 5, flow_y - 2, total_width + 10, text_height + 4)
            bg_color = (0, 0, 0, alpha // 3)  # 半透明黑色背景
            bg_surface = pygame.Surface((total_width + 10, text_height + 4), pygame.SRCALPHA)
            bg_surface.fill(bg_color)
            self.screen.blit(bg_surface, (flow_x - 5, flow_y - 2))
    
    def _render_engine(self, engine: EngineElement):
        """绘制发动机"""
        # 绘制发动机主体
        engine_rect = pygame.Rect(engine.x - 10, engine.y - 5, 20, 10)
        pygame.draw.rect(self.screen, self.colors['boat'], engine_rect, 2)
        
        # 绘制振动效果
        vibration = engine.vibration_amplitude * math.sin(time.time() * engine.vibration_frequency * 10)
        pygame.draw.circle(self.screen, self.colors['boat'], 
                         (int(engine.x + vibration), int(engine.y)), 3)
    
    def _render_splash(self, splash: SplashElement):
        """绘制水花"""
        # 绘制水滴
        for i in range(splash.droplet_count):
            angle = (i / splash.droplet_count) * 2 * math.pi
            radius = (i / splash.droplet_count) * splash.max_radius
            x = splash.x + radius * math.cos(angle)
            y = splash.y + radius * math.sin(angle)
            pygame.draw.circle(self.screen, self.colors['water'], 
                             (int(x), int(y)), 2)
    
    def _render_rustle(self, rustle: RustleElement):
        """绘制树叶沙沙声"""
        # 绘制树叶
        for i in range(rustle.leaf_count):
            sway = rustle.sway_amplitude * math.sin(time.time() * 2 + i)
            x = rustle.x + i * 15 + sway
            y = rustle.y + i * 5
            # 绘制简单的叶子形状
            leaf_points = [(x, y), (x + 8, y - 3), (x + 12, y), (x + 8, y + 3)]
            pygame.draw.polygon(self.screen, self.colors['bird'], leaf_points, 1)
    
    def _render_footstep(self, footstep: FootstepElement):
        """绘制脚步声"""
        # 绘制脚印
        pygame.draw.ellipse(self.screen, self.colors['ink'], 
                          (footstep.x - footstep.step_size/2, footstep.y - 5, 
                           footstep.step_size, 10), 2)
        
        # 绘制灰尘颗粒
        for i in range(footstep.dust_particles):
            dust_x = footstep.x + np.random.uniform(-10, 10)
            dust_y = footstep.y + np.random.uniform(-5, 5)
            pygame.draw.circle(self.screen, self.colors['wind'], 
                             (int(dust_x), int(dust_y)), 1)
    
    def _render_rain(self, rain: RainElement):
        """绘制雨声"""
        # 绘制雨滴
        for i in range(rain.droplet_density):
            x = np.random.uniform(rain.area[0], rain.area[2])
            y = np.random.uniform(rain.area[1], rain.area[3])
            # 绘制雨滴线条
            end_y = y + 10
            pygame.draw.line(self.screen, self.colors['water'], 
                           (x, y), (x, end_y), 1)
    
    def _render_thunder(self, thunder: ThunderElement):
        """绘制雷声"""
        # 绘制闪电
        for i in range(thunder.bolt_count):
            bolt_x = thunder.x + i * 20
            bolt_points = [
                (bolt_x, thunder.y),
                (bolt_x + 10, thunder.y + 20),
                (bolt_x - 5, thunder.y + 30),
                (bolt_x + 15, thunder.y + 50)
            ]
            pygame.draw.lines(self.screen, self.colors['whistle'], False, bolt_points, 3)
        
        # 绘制闪光效果
        if thunder.flash_intensity > 0.7:
            flash_rect = pygame.Rect(0, 0, self.width, self.height)
            flash_surface = pygame.Surface((self.width, self.height))
            flash_surface.set_alpha(int(thunder.flash_intensity * 50))
            flash_surface.fill((255, 255, 255))
            self.screen.blit(flash_surface, (0, 0))
    
    def _render_time_axis(self):
        """绘制时间轴"""
        # 绘制左声道时间轴背景
        pygame.draw.rect(self.screen, self.colors['time_marker'], 
                        (self.time_axis_x, 30, self.time_axis_width, self.left_water_level - 20))
        
        # 绘制右声道时间轴背景
        pygame.draw.rect(self.screen, self.colors['time_marker'], 
                        (self.time_axis_x, self.right_sky_level, self.time_axis_width, self.height - self.right_sky_level - 20))
        
        # 绘制时间标记
        for marker in self.time_markers:
            # 根据声道调整位置
            if marker.get('channel') == 'right':
                x_pos = self.time_axis_x + self.time_axis_width // 2 + 5
            else:
                x_pos = self.time_axis_x + self.time_axis_width // 2 - 5
            
            # 根据声音类型选择颜色
            color = self.colors.get(marker['sound_type'].value, self.colors['ink'])
            
            pygame.draw.circle(self.screen, color, 
                             (x_pos, int(marker['y'])), 
                             int(4 + marker['intensity'] * 6))  # 减小标记大小以适应更小的区域
    
    def handle_events(self):
        """处理事件"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_t:
                    # 生成测试声音事件
                    self._generate_test_events()
    
    def _generate_test_events(self):
        """生成测试声音事件"""
        from canal_analyzer import SoundEvent, SoundType, AudioFeatures
        
        # 创建测试特征
        test_features = AudioFeatures(
            low_energy_ratio=0.5, mid_energy_ratio=0.3, high_energy_ratio=0.2,
            spectral_centroid=800, spectral_flatness=0.3, zero_crossing_rate=0.1,
            peak_frequency=440, peak_prominence=0.7, harmonic_score=0.4,
            transient_energy=0.2, rms_energy=0.3, timestamp=time.time()
        )
        
        # 生成不同类型的测试事件
        test_events = [
            SoundEvent(SoundType.BOAT, 0.7, 0.8, test_features, time.time()),
            SoundEvent(SoundType.DROP, 0.5, 0.6, test_features, time.time()),
            SoundEvent(SoundType.BIRD, 0.6, 0.7, test_features, time.time()),
            SoundEvent(SoundType.WHISTLE, 0.8, 0.9, test_features, time.time())
        ]
        
        for i, test_event in enumerate(test_events):
            channel = 'left' if i % 2 == 0 else 'right'
            self.add_sound_event(test_event, channel)
            print(f"生成测试事件: {test_event.sound_type.value} ({channel}声道)")
    
    def run(self):
        """主循环"""
        while self.running:
            dt = self.clock.tick(60) / 1000.0  # 60 FPS
            
            self.handle_events()
            self.update(dt)
            self.render()
        
        pygame.quit()


if __name__ == "__main__":
    # 测试代码（不依赖外部分析器）- 设置窗口尺寸为1680x1200
    visualizer = CanalVisualizer(width=1680, height=1200)
    
    try:
        # 如果可用则使用真实的类型
        from canal_analyzer import AudioFeatures as _AF
        AF = _AF
    except Exception:
        # 使用本地的最小特征
        AF = DummyFeatures
    
    test_features = AF(
        low_energy_ratio=0.5, mid_energy_ratio=0.3, high_energy_ratio=0.2,
        spectral_centroid=800, spectral_flatness=0.3, zero_crossing_rate=0.1,
        peak_frequency=440, peak_prominence=0.7, harmonic_score=0.4,
        transient_energy=0.2, rms_energy=0.3, timestamp=time.time()
    )
    
    # 在左右声道各添加几种事件以查看同心圆布局
    demo_events = [
        SoundEvent(SoundType.WATER, 0.6, 0.9, test_features, time.time()),
        SoundEvent(SoundType.BOAT, 0.7, 0.8, test_features, time.time()),
        SoundEvent(SoundType.WHISTLE, 0.8, 0.9, test_features, time.time()),
        SoundEvent(SoundType.BIRD, 0.5, 0.7, test_features, time.time()),
        SoundEvent(SoundType.WIND, 0.4, 0.6, test_features, time.time()),
        SoundEvent(SoundType.DROP, 0.6, 0.9, test_features, time.time()),
    ]
    
    for i, ev in enumerate(demo_events):
        ch = 'left' if i % 2 == 0 else 'right'
        visualizer.add_sound_event(ev, ch)
    
    visualizer.run()
