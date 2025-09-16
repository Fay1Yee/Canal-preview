"""
Canal Audio Analyzer - 运河声音分析器
实现从麦克风到画面的完整声音可视化系统
"""

import numpy as np
import librosa
from scipy import signal
from typing import Dict, Tuple, List, Optional
import time
from dataclasses import dataclass
from enum import Enum


class SoundType(Enum):
    """声音类型枚举"""
    BOAT = "boat"           # 船（发动机/马达）
    WATER = "water"         # 流水/浪
    DROP = "drop"           # 滴水/水滴击打
    WHISTLE = "whistle"     # 汽笛/船鸣
    BIRD = "bird"           # 鸟鸣
    WIND = "wind"           # 风/环境底噪
    ENGINE = "engine"       # 发动机
    SPLASH = "splash"       # 水花
    RUSTLE = "rustle"       # 树叶沙沙声
    FOOTSTEP = "footstep"   # 脚步声
    RAIN = "rain"           # 雨声
    THUNDER = "thunder"     # 雷声
    UNKNOWN = "unknown"     # 未知


@dataclass
class AudioFeatures:
    """音频特征数据类"""
    # 频段能量占比
    low_energy_ratio: float      # 20-300 Hz
    mid_energy_ratio: float      # 300-2000 Hz  
    high_energy_ratio: float     # 2000-8000 Hz
    
    # 频谱特征
    spectral_centroid: float     # 谱质心
    spectral_flatness: float     # 谱平坦度
    zero_crossing_rate: float    # 零交率
    
    # 峰值特征
    peak_frequency: float        # 峰值频率
    peak_prominence: float       # 峰值突出度
    
    # 谐波特征
    harmonic_score: float        # 谐波评分
    
    # 瞬态特征
    transient_energy: float      # 瞬态/冲击感
    rms_energy: float           # 整体能量
    
    # 时间戳
    timestamp: float


@dataclass
class SoundEvent:
    """声音事件数据类"""
    sound_type: SoundType
    intensity: float            # 0.0 - 1.0
    confidence: float           # 置信度
    features: AudioFeatures
    timestamp: float


class CanalAudioAnalyzer:
    """运河音频分析器"""
    
    def __init__(self, sample_rate: int = 16000, window_size: float = 0.5):
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.window_samples = int(sample_rate * window_size)
        
        # 频段定义
        self.low_freq_range = (20, 300)      # 低频
        self.mid_freq_range = (300, 2000)    # 中频
        self.high_freq_range = (2000, 8000)  # 高频
        
        # 历史数据用于平滑
        self.event_history = []
        self.feature_history = []
        self.max_history = 10
        
        # 节流控制
        self.last_event_time = 0
        self.min_event_interval = 0.3  # 最小事件间隔（秒）
        
        print(f"Canal Audio Analyzer initialized: {sample_rate}Hz, {window_size}s window")
    
    def analyze_audio_chunk(self, audio_data: np.ndarray) -> Optional[SoundEvent]:
        """
        分析音频块，返回声音事件
        
        Args:
            audio_data: 音频数据 (window_samples 长度)
            
        Returns:
            SoundEvent 或 None（如果没有检测到显著事件）
        """
        if len(audio_data) < self.window_samples:
            return None
        
        # 提取音频特征
        features = self._extract_features(audio_data)
        
        # 分类声音类型
        sound_type, confidence = self._classify_sound(features)
        
        # 计算强度
        intensity = self._calculate_intensity(features, sound_type)
        
        # 节流控制
        current_time = time.time()
        if current_time - self.last_event_time < self.min_event_interval:
            return None
        
        # 创建声音事件
        event = SoundEvent(
            sound_type=sound_type,
            intensity=intensity,
            confidence=confidence,
            features=features,
            timestamp=current_time
        )
        
        # 更新历史
        self._update_history(event)
        self.last_event_time = current_time
        
        return event
    
    def _extract_features(self, audio_data: np.ndarray) -> AudioFeatures:
        """提取音频特征"""
        # 计算频谱
        fft = np.fft.fft(audio_data)
        freqs = np.fft.fftfreq(len(fft), 1/self.sample_rate)
        magnitude = np.abs(fft)
        
        # 只取正频率部分
        positive_freqs = freqs[:len(freqs)//2]
        positive_magnitude = magnitude[:len(magnitude)//2]
        
        # 1. 频段能量占比
        low_energy = self._get_band_energy(positive_freqs, positive_magnitude, self.low_freq_range)
        mid_energy = self._get_band_energy(positive_freqs, positive_magnitude, self.mid_freq_range)
        high_energy = self._get_band_energy(positive_freqs, positive_magnitude, self.high_freq_range)
        
        total_energy = low_energy + mid_energy + high_energy
        if total_energy > 0:
            low_energy_ratio = low_energy / total_energy
            mid_energy_ratio = mid_energy / total_energy
            high_energy_ratio = high_energy / total_energy
        else:
            low_energy_ratio = mid_energy_ratio = high_energy_ratio = 0.0
        
        # 2. 谱质心
        spectral_centroid = np.sum(positive_freqs * positive_magnitude) / np.sum(positive_magnitude)
        if np.isnan(spectral_centroid):
            spectral_centroid = 0.0
        
        # 3. 谱平坦度
        geometric_mean = np.exp(np.mean(np.log(positive_magnitude + 1e-10)))
        arithmetic_mean = np.mean(positive_magnitude)
        spectral_flatness = geometric_mean / (arithmetic_mean + 1e-10)
        
        # 4. 零交率
        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio_data))
        
        # 5. 峰值频率与突出度
        peak_indices, peak_properties = signal.find_peaks(positive_magnitude, height=np.max(positive_magnitude)*0.1)
        if len(peak_indices) > 0:
            # 找到最突出的峰值
            prominences = peak_properties['peak_heights']
            max_prominence_idx = np.argmax(prominences)
            peak_frequency = positive_freqs[peak_indices[max_prominence_idx]]
            peak_prominence = prominences[max_prominence_idx] / np.max(positive_magnitude)
        else:
            peak_frequency = 0.0
            peak_prominence = 0.0
        
        # 6. 谐波评分
        harmonic_score = self._calculate_harmonic_score(positive_freqs, positive_magnitude)
        
        # 7. 瞬态能量
        transient_energy = self._calculate_transient_energy(audio_data)
        
        # 8. RMS能量
        rms_energy = np.sqrt(np.mean(audio_data**2))
        
        return AudioFeatures(
            low_energy_ratio=low_energy_ratio,
            mid_energy_ratio=mid_energy_ratio,
            high_energy_ratio=high_energy_ratio,
            spectral_centroid=spectral_centroid,
            spectral_flatness=spectral_flatness,
            zero_crossing_rate=zero_crossing_rate,
            peak_frequency=peak_frequency,
            peak_prominence=peak_prominence,
            harmonic_score=harmonic_score,
            transient_energy=transient_energy,
            rms_energy=rms_energy,
            timestamp=time.time()
        )
    
    def _get_band_energy(self, freqs: np.ndarray, magnitude: np.ndarray, freq_range: Tuple[float, float]) -> float:
        """计算指定频段的能量"""
        mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
        return np.sum(magnitude[mask]**2)
    
    def _calculate_harmonic_score(self, freqs: np.ndarray, magnitude: np.ndarray) -> float:
        """计算谐波评分"""
        # 找到主要峰值
        peak_indices, _ = signal.find_peaks(magnitude, height=np.max(magnitude)*0.2)
        
        if len(peak_indices) < 2:
            return 0.0
        
        # 检查是否存在倍频关系
        fundamental_freq = freqs[peak_indices[0]]
        harmonic_score = 0.0
        
        for peak_idx in peak_indices[1:]:
            peak_freq = freqs[peak_idx]
            # 检查是否是基频的整数倍
            ratio = peak_freq / fundamental_freq
            if abs(ratio - round(ratio)) < 0.1:  # 允许10%的误差
                harmonic_score += 1.0
        
        return harmonic_score / len(peak_indices)
    
    def _calculate_transient_energy(self, audio_data: np.ndarray) -> float:
        """计算瞬态能量"""
        # 使用短时能量变化检测瞬态
        window_size = int(self.sample_rate * 0.05)  # 50ms窗口
        if len(audio_data) < window_size * 2:
            return 0.0
        
        # 计算滑动窗口能量
        energies = []
        for i in range(0, len(audio_data) - window_size, window_size // 2):
            window = audio_data[i:i + window_size]
            energy = np.mean(window**2)
            energies.append(energy)
        
        # 计算能量变化率
        if len(energies) > 1:
            energy_diff = np.diff(energies)
            transient_energy = np.max(np.abs(energy_diff))
        else:
            transient_energy = 0.0
        
        return transient_energy
    
    def _classify_sound(self, features: AudioFeatures) -> Tuple[SoundType, float]:
        """
        使用启发式规则分类声音类型
        
        Returns:
            (声音类型, 置信度)
        """
        # 船（发动机/马达）
        boat_score = 0.0
        if features.low_energy_ratio > 0.4:  # 低频占主导
            boat_score += 0.3
        if features.spectral_centroid < 1000:  # 重心偏低
            boat_score += 0.3
        if features.harmonic_score > 0.3:  # 有谐波
            boat_score += 0.4
        
        # 流水/浪
        water_score = 0.0
        if features.high_energy_ratio > 0.2:  # 高频不低
            water_score += 0.3
        if features.spectral_flatness > 0.3:  # 像噪声
            water_score += 0.4
        if features.rms_energy > 0.1:  # 有一定能量
            water_score += 0.3
        
        # 滴水/水滴击打
        drop_score = 0.0
        if features.transient_energy > 0.5:  # 瞬态强
            drop_score += 0.4
        if features.high_energy_ratio > 0.3:  # 高频比例高
            drop_score += 0.3
        if features.peak_prominence > 0.6:  # 有尖峰
            drop_score += 0.3
        
        # 汽笛/船鸣
        whistle_score = 0.0
        if 300 <= features.peak_frequency <= 800:  # 中低频尖峰
            whistle_score += 0.4
        if features.peak_prominence > 0.7:  # 非常突出
            whistle_score += 0.4
        if features.spectral_flatness < 0.2:  # 不像噪声
            whistle_score += 0.2
        
        # 鸟鸣
        bird_score = 0.0
        if features.high_energy_ratio > 0.3:  # 高频多
            bird_score += 0.3
        if features.zero_crossing_rate > 0.1:  # 零交率高
            bird_score += 0.3
        if features.spectral_flatness < 0.4:  # 不只是噪声
            bird_score += 0.4
        
        # 风/环境底噪
        wind_score = 0.0
        if features.spectral_flatness > 0.5:  # 很平坦
            wind_score += 0.4
        if features.rms_energy < 0.05:  # 能量低
            wind_score += 0.3
        if features.peak_prominence < 0.3:  # 无明显峰值
            wind_score += 0.3
        
        # 计算新声音类型的得分
        engine_score = self._score_engine(features)
        splash_score = self._score_splash(features)
        rustle_score = self._score_rustle(features)
        footstep_score = self._score_footstep(features)
        rain_score = self._score_rain(features)
        thunder_score = self._score_thunder(features)
        
        # 选择得分最高的类型
        scores = {
            SoundType.BOAT: boat_score,
            SoundType.WATER: water_score,
            SoundType.DROP: drop_score,
            SoundType.WHISTLE: whistle_score,
            SoundType.BIRD: bird_score,
            SoundType.WIND: wind_score,
            SoundType.ENGINE: engine_score,
            SoundType.SPLASH: splash_score,
            SoundType.RUSTLE: rustle_score,
            SoundType.FOOTSTEP: footstep_score,
            SoundType.RAIN: rain_score,
            SoundType.THUNDER: thunder_score
        }
        
        best_type = max(scores, key=scores.get)
        confidence = scores[best_type]
        
        # 如果置信度太低，返回未知
        if confidence < 0.3:
            return SoundType.UNKNOWN, confidence
        
        return best_type, confidence
    
    def _score_engine(self, features: AudioFeatures) -> float:
        """评分发动机声音"""
        engine_score = 0.0
        
        # 发动机特征：低频、持续、有规律
        if features.spectral_centroid < 500:  # 低频
            engine_score += 0.4
        if features.rms_energy > 0.1:  # 能量较高
            engine_score += 0.3
        if features.harmonic_score > 0.6:  # 谐波丰富
            engine_score += 0.3
        if features.peak_frequency < 200:  # 主频低
            engine_score += 0.2
        
        return min(1.0, engine_score)
    
    def _score_splash(self, features: AudioFeatures) -> float:
        """评分水花声音"""
        splash_score = 0.0
        
        # 水花特征：瞬态、高频、不规则
        if features.transient_energy > 0.3:  # 瞬态强
            splash_score += 0.4
        if features.spectral_centroid > 1000:  # 高频
            splash_score += 0.3
        if features.zero_crossing_rate > 0.2:  # 不规则
            splash_score += 0.3
        if features.peak_prominence < 0.4:  # 无明显主频
            splash_score += 0.2
        
        return min(1.0, splash_score)
    
    def _score_rustle(self, features: AudioFeatures) -> float:
        """评分树叶沙沙声"""
        rustle_score = 0.0
        
        # 沙沙声特征：高频、不规则、能量中等
        if features.spectral_centroid > 800:  # 中高频
            rustle_score += 0.3
        if features.zero_crossing_rate > 0.15:  # 不规则
            rustle_score += 0.3
        if 0.05 < features.rms_energy < 0.2:  # 能量中等
            rustle_score += 0.2
        if features.spectral_flatness > 0.4:  # 频谱平坦
            rustle_score += 0.2
        
        return min(1.0, rustle_score)
    
    def _score_footstep(self, features: AudioFeatures) -> float:
        """评分脚步声"""
        footstep_score = 0.0
        
        # 脚步声特征：瞬态、低频、短促
        if features.transient_energy > 0.4:  # 瞬态强
            footstep_score += 0.4
        if features.spectral_centroid < 600:  # 低频
            footstep_score += 0.3
        if features.rms_energy > 0.08:  # 有一定能量
            footstep_score += 0.2
        if features.peak_frequency < 300:  # 主频低
            footstep_score += 0.1
        
        return min(1.0, footstep_score)
    
    def _score_rain(self, features: AudioFeatures) -> float:
        """评分雨声"""
        rain_score = 0.0
        
        # 雨声特征：高频、持续、不规则
        if features.spectral_centroid > 1000:  # 高频
            rain_score += 0.3
        if features.zero_crossing_rate > 0.2:  # 不规则
            rain_score += 0.3
        if features.rms_energy > 0.05:  # 持续能量
            rain_score += 0.2
        if features.spectral_flatness > 0.5:  # 频谱平坦
            rain_score += 0.2
        
        return min(1.0, rain_score)
    
    def _score_thunder(self, features: AudioFeatures) -> float:
        """评分雷声"""
        thunder_score = 0.0
        
        # 雷声特征：低频、高能量、瞬态
        if features.spectral_centroid < 300:  # 低频
            thunder_score += 0.4
        if features.rms_energy > 0.3:  # 高能量
            thunder_score += 0.3
        if features.transient_energy > 0.5:  # 强瞬态
            thunder_score += 0.3
        if features.peak_frequency < 150:  # 主频很低
            thunder_score += 0.2
        
        return min(1.0, thunder_score)
    
    def _calculate_intensity(self, features: AudioFeatures, sound_type: SoundType) -> float:
        """计算声音强度"""
        # 基础强度基于RMS能量
        base_intensity = min(features.rms_energy * 10, 1.0)
        
        # 根据声音类型调整强度计算
        if sound_type == SoundType.BOAT:
            # 船：主要看低频能量
            intensity = base_intensity * (0.5 + features.low_energy_ratio)
        elif sound_type == SoundType.WATER:
            # 水：看整体能量和频谱平坦度
            intensity = base_intensity * (0.3 + features.spectral_flatness)
        elif sound_type == SoundType.DROP:
            # 滴水：看瞬态能量
            intensity = min(features.transient_energy * 2, 1.0)
        elif sound_type == SoundType.WHISTLE:
            # 汽笛：看峰值突出度
            intensity = base_intensity * (0.2 + features.peak_prominence)
        elif sound_type == SoundType.BIRD:
            # 鸟：看高频和零交率
            intensity = base_intensity * (0.4 + features.high_energy_ratio + features.zero_crossing_rate)
        elif sound_type == SoundType.WIND:
            # 风：看整体能量
            intensity = base_intensity * 0.5
        else:
            intensity = base_intensity
        
        return min(intensity, 1.0)
    
    def _update_history(self, event: SoundEvent):
        """更新历史记录"""
        self.event_history.append(event)
        self.feature_history.append(event.features)
        
        # 保持历史记录长度
        if len(self.event_history) > self.max_history:
            self.event_history.pop(0)
            self.feature_history.pop(0)
    
    def get_recent_events(self, duration: float = 5.0) -> List[SoundEvent]:
        """获取最近的事件"""
        current_time = time.time()
        cutoff_time = current_time - duration
        
        return [event for event in self.event_history if event.timestamp > cutoff_time]
    
    def get_smoothed_intensity(self, sound_type: SoundType, window: float = 2.0) -> float:
        """获取平滑后的强度"""
        current_time = time.time()
        cutoff_time = current_time - window
        
        recent_events = [event for event in self.event_history 
                        if event.timestamp > cutoff_time and event.sound_type == sound_type]
        
        if not recent_events:
            return 0.0
        
        # 加权平均，越近的事件权重越高
        weights = []
        intensities = []
        
        for event in recent_events:
            time_diff = current_time - event.timestamp
            weight = np.exp(-time_diff / window)  # 指数衰减权重
            weights.append(weight)
            intensities.append(event.intensity)
        
        weights = np.array(weights)
        intensities = np.array(intensities)
        
        if np.sum(weights) > 0:
            return np.sum(weights * intensities) / np.sum(weights)
        else:
            return 0.0


if __name__ == "__main__":
    # 测试代码
    analyzer = CanalAudioAnalyzer()
    
    # 生成测试音频
    t = np.linspace(0, 0.5, 8000)
    test_audio = np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))
    
    # 分析音频
    event = analyzer.analyze_audio_chunk(test_audio)
    
    if event:
        print(f"检测到声音: {event.sound_type.value}")
        print(f"强度: {event.intensity:.3f}")
        print(f"置信度: {event.confidence:.3f}")
    else:
        print("未检测到显著声音事件")
