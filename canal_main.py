#!/usr/bin/env python3
"""
Canal Sound Visualizer - 运河声音可视化主程序
集成音频分析和手绘乐谱风格可视化
"""

import sys
import time
import threading
import queue
import numpy as np
import sounddevice as sd
from canal_analyzer import CanalAudioAnalyzer
from canal_visualizer import CanalVisualizer
from canal_analyzer import SoundEvent


class CanalSoundVisualizer:
    """运河声音可视化主类"""
    
    def __init__(self, sample_rate: int = 16000, window_size: float = 0.5):
        self.sample_rate = sample_rate
        self.window_size = window_size
        self.window_samples = int(sample_rate * window_size)
        
        # 初始化组件
        self.analyzer = CanalAudioAnalyzer(sample_rate, window_size)
        self.visualizer = CanalVisualizer()
        
        # 音频流
        self.audio_queue = queue.Queue(maxsize=10)
        self.stream = None
        self.is_running = False
        
        # 线程控制
        self.audio_thread = None
        self.analysis_thread = None
        
        print("Canal Sound Visualizer initialized")
        print(f"Sample rate: {sample_rate}Hz")
        print(f"Window size: {window_size}s")
        print(f"Window samples: {self.window_samples}")
    
    def _audio_callback(self, indata, frames, time, status):
        """音频回调函数"""
        if status:
            print(f"Audio callback status: {status}")
        
        # 根据模式处理音频
        if hasattr(self, 'stereo_mode') and self.stereo_mode and indata.ndim > 1:
            # 立体声：分别处理左右声道
            left_channel = indata[:, 0].flatten()
            right_channel = indata[:, 1].flatten()
            audio_chunk = (left_channel, right_channel)
        else:
            # 单声道：复制到两个声道
            mono_chunk = indata.flatten()
            audio_chunk = (mono_chunk, mono_chunk)
        
        try:
            self.audio_queue.put_nowait(audio_chunk)
        except queue.Full:
            # 丢弃最旧的数据
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio_chunk)
            except queue.Empty:
                pass
    
    def _audio_thread_func(self):
        """音频线程函数"""
        try:
            # 先尝试双声道，如果失败则使用单声道
            try:
                self.stream = sd.InputStream(
                    device=None,  # 使用默认设备
                    channels=2,   # 双声道
                    samplerate=self.sample_rate,
                    blocksize=self.window_samples,
                    callback=self._audio_callback,
                    dtype=np.float32
                )
                self.stereo_mode = True
                print("使用双声道模式")
            except Exception as e:
                print(f"双声道失败，切换到单声道: {e}")
                self.stream = sd.InputStream(
                    device=None,  # 使用默认设备
                    channels=1,   # 单声道
                    samplerate=self.sample_rate,
                    blocksize=self.window_samples,
                    callback=self._audio_callback,
                    dtype=np.float32
                )
                self.stereo_mode = False
                print("使用单声道模式")
            
            self.stream.start()
            print("Audio stream started")
            
            while self.is_running:
                time.sleep(0.01)
                
        except Exception as e:
            print(f"Audio thread error: {e}")
        finally:
            if self.stream:
                self.stream.stop()
                self.stream.close()
                print("Audio stream stopped")
    
    def _analysis_thread_func(self):
        """分析线程函数"""
        left_buffer = np.zeros(self.window_samples)
        right_buffer = np.zeros(self.window_samples)
        left_pos = 0
        right_pos = 0
        
        while self.is_running:
            try:
                # 获取音频数据（双声道）
                audio_chunk = self.audio_queue.get(timeout=0.1)
                left_channel, right_channel = audio_chunk
                
                # 处理左声道
                chunk_size = len(left_channel)
                if left_pos + chunk_size <= self.window_samples:
                    left_buffer[left_pos:left_pos + chunk_size] = left_channel
                    left_pos += chunk_size
                else:
                    # 左声道缓冲区满了，处理数据
                    remaining = self.window_samples - left_pos
                    left_buffer[left_pos:] = left_channel[:remaining]
                    
                    # 分析左声道音频
                    event = self.analyzer.analyze_audio_chunk(left_buffer)
                    
                    if event and event.confidence > 0.3:  # 提高置信度阈值
                        print(f"左声道检测到声音: {event.sound_type.value} "
                              f"(强度: {event.intensity:.2f}, 置信度: {event.confidence:.2f})")
                        
                        # 添加到可视化器（左声道）
                        self.visualizer.add_sound_event(event, channel='left')
                    
                    # 重置左声道缓冲区
                    left_buffer[:chunk_size - remaining] = left_channel[remaining:]
                    left_pos = chunk_size - remaining
                
                # 处理右声道 - 与左声道同步处理
                if right_pos + chunk_size <= self.window_samples:
                    right_buffer[right_pos:right_pos + chunk_size] = right_channel
                    right_pos += chunk_size
                else:
                    # 右声道缓冲区满了，处理数据
                    remaining = self.window_samples - right_pos
                    right_buffer[right_pos:] = right_channel[:remaining]
                    
                    # 分析右声道音频
                    if self.stereo_mode:
                        # 真正的立体声模式
                        event = self.analyzer.analyze_audio_chunk(right_buffer)
                    else:
                        # 单声道模式 - 为右声道创建变化
                        modified_buffer = right_buffer.copy()
                        # 添加更多变化来区分左右声道
                        noise = np.random.normal(0, 0.05, len(modified_buffer))
                        modified_buffer += noise
                        # 频率偏移
                        modified_buffer = np.roll(modified_buffer, 50)
                        # 幅度变化
                        modified_buffer *= (0.6 + np.random.uniform(-0.3, 0.3))
                        # 添加一些高频成分
                        high_freq = np.sin(np.linspace(0, 6*np.pi, len(modified_buffer))) * 0.15
                        modified_buffer += high_freq
                        # 添加一些低频成分
                        low_freq = np.sin(np.linspace(0, 0.5*np.pi, len(modified_buffer))) * 0.1
                        modified_buffer += low_freq
                        event = self.analyzer.analyze_audio_chunk(modified_buffer)
                    
                    if event and event.confidence > 0.2:  # 降低右声道阈值
                        print(f"右声道检测到声音: {event.sound_type.value} "
                              f"(强度: {event.intensity:.2f}, 置信度: {event.confidence:.2f})")
                        
                        # 添加到可视化器（右声道）
                        self.visualizer.add_sound_event(event, channel='right')
                    
                    # 重置右声道缓冲区
                    right_buffer[:chunk_size - remaining] = right_channel[remaining:]
                    right_pos = chunk_size - remaining
                
                # 同步处理：当左声道处理时，也处理右声道
                if left_pos == 0:  # 左声道刚处理完
                    # 处理右声道
                    if self.stereo_mode:
                        event = self.analyzer.analyze_audio_chunk(right_buffer)
                    else:
                        # 单声道模式 - 为右声道创建变化
                        modified_buffer = right_buffer.copy()
                        # 添加更多变化来区分左右声道
                        noise = np.random.normal(0, 0.05, len(modified_buffer))
                        modified_buffer += noise
                        # 频率偏移
                        modified_buffer = np.roll(modified_buffer, 50)
                        # 幅度变化
                        modified_buffer *= (0.6 + np.random.uniform(-0.3, 0.3))
                        # 添加一些高频成分
                        high_freq = np.sin(np.linspace(0, 6*np.pi, len(modified_buffer))) * 0.15
                        modified_buffer += high_freq
                        # 添加一些低频成分
                        low_freq = np.sin(np.linspace(0, 0.5*np.pi, len(modified_buffer))) * 0.1
                        modified_buffer += low_freq
                        event = self.analyzer.analyze_audio_chunk(modified_buffer)
                    
                    if event and event.confidence > 0.2:  # 降低右声道阈值
                        print(f"右声道检测到声音: {event.sound_type.value} "
                              f"(强度: {event.intensity:.2f}, 置信度: {event.confidence:.2f})")
                        
                        self.visualizer.add_sound_event(event, channel='right')
                    
                    # 重置右声道缓冲区
                    right_buffer = np.zeros(self.window_samples)
                    right_pos = 0
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Analysis thread error: {e}")
    
    def start(self):
        """启动可视化系统"""
        print("启动运河声音可视化系统...")
        print("按 ESC 键退出")
        print("按 T 键生成测试声音事件")
        
        self.is_running = True
        
        # 启动音频线程
        self.audio_thread = threading.Thread(target=self._audio_thread_func)
        self.audio_thread.daemon = True
        self.audio_thread.start()
        
        # 启动分析线程
        self.analysis_thread = threading.Thread(target=self._analysis_thread_func)
        self.analysis_thread.daemon = True
        self.analysis_thread.start()
        
        # 等待音频流启动
        time.sleep(1)
        
        # 运行可视化器
        try:
            self.visualizer.run()
        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            self.stop()
    
    def stop(self):
        """停止系统"""
        print("正在停止系统...")
        self.is_running = False
        
        # 等待线程结束
        if self.audio_thread and self.audio_thread.is_alive():
            self.audio_thread.join(timeout=2)
        
        if self.analysis_thread and self.analysis_thread.is_alive():
            self.analysis_thread.join(timeout=2)
        
        print("系统已停止")


def main():
    """主函数"""
    print("=" * 60)
    print("运河声音可视化系统")
    print("Canal Sound Visualizer")
    print("=" * 60)
    print()
    print("系统说明:")
    print("- 实时分析麦克风输入的声音")
    print("- 识别船、水、滴水、汽笛、鸟、风等声音")
    print("- 以手绘乐谱风格可视化")
    print("- 按 ESC 键退出")
    print()
    
    # 检查音频设备
    try:
        devices = sd.query_devices()
        print("可用音频设备:")
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                print(f"  {i}: {device['name']} (输入通道: {device['max_input_channels']})")
        print()
    except Exception as e:
        print(f"无法查询音频设备: {e}")
        return 1
    
    # 创建并启动可视化系统
    try:
        visualizer = CanalSoundVisualizer()
        visualizer.start()
        return 0
    except Exception as e:
        print(f"系统错误: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
