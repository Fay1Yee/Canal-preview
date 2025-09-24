#!/usr/bin/env python3
"""
Canal Desktop Widget - 运河声音可视化桌面小组件
固定在屏幕程序坞上方的音频可视化悬浮窗
"""

import sys
import time
import threading
import queue
import numpy as np
import sounddevice as sd
import pygame
import tkinter as tk
from tkinter import ttk
from canal_analyzer import CanalAudioAnalyzer
from canal_visualizer import CanalVisualizer
from canal_analyzer import SoundEvent


class CanalDesktopWidget:
    """运河声音可视化桌面小组件"""
    
    def __init__(self, width: int = 800, height: int = 120, sample_rate: int = 16000):
        self.width = width
        self.height = height
        self.sample_rate = sample_rate
        self.window_size = 0.3  # 更短的窗口以获得更快的响应
        self.window_samples = int(sample_rate * self.window_size)
        
        # 初始化组件
        self.analyzer = CanalAudioAnalyzer(sample_rate, self.window_size)
        
        # 音频流
        self.audio_queue = queue.Queue(maxsize=5)
        self.stream = None
        self.is_running = False
        
        # 线程控制
        self.audio_thread = None
        self.analysis_thread = None
        
        # 可视化数据
        self.visual_elements = []
        self.background_waves = []
        
        # 初始化GUI
        self._init_gui()
        self._init_pygame()
        
        print("Canal Desktop Widget initialized")
        print(f"Size: {width}x{height}")
        print(f"Sample rate: {sample_rate}Hz")
    
    def _init_gui(self):
        """初始化GUI窗口"""
        self.root = tk.Tk()
        self.root.title("Canal Audio Visualizer")
        self.root.geometry(f"{self.width}x{self.height + 40}")  # 额外空间给控制按钮
        
        # 设置窗口属性
        self.root.attributes('-topmost', True)  # 置顶
        self.root.resizable(False, False)  # 不可调整大小
        
        # 获取屏幕尺寸并定位到程序坞上方
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        
        # 假设程序坞高度约为80像素，留出一些边距
        dock_height = 100
        x = (screen_width - self.width) // 2  # 水平居中
        y = screen_height - self.height - dock_height - 40  # 程序坞上方
        
        self.root.geometry(f"{self.width}x{self.height + 40}+{x}+{y}")
        
        # 控制面板
        control_frame = ttk.Frame(self.root)
        control_frame.pack(fill=tk.X, padx=5, pady=2)
        
        # 开始/停止按钮
        self.start_button = ttk.Button(control_frame, text="开始", command=self.toggle_recording)
        self.start_button.pack(side=tk.LEFT, padx=2)
        
        # 状态标签
        self.status_label = ttk.Label(control_frame, text="就绪")
        self.status_label.pack(side=tk.LEFT, padx=10)
        
        # 音量指示器
        self.volume_var = tk.DoubleVar()
        self.volume_bar = ttk.Progressbar(control_frame, variable=self.volume_var, maximum=100)
        self.volume_bar.pack(side=tk.RIGHT, padx=5, fill=tk.X, expand=True)
        
        # 音量标签
        ttk.Label(control_frame, text="音量:").pack(side=tk.RIGHT)
        
        # Pygame 嵌入框架
        self.pygame_frame = tk.Frame(self.root, width=self.width, height=self.height, bg='black')
        self.pygame_frame.pack(fill=tk.BOTH, expand=True)
        self.pygame_frame.pack_propagate(False)
    
    def _init_pygame(self):
        """初始化Pygame"""
        pygame.init()
        
        # 获取嵌入窗口的ID
        import os
        os.environ['SDL_WINDOWID'] = str(self.pygame_frame.winfo_id())
        
        # 创建Pygame显示表面
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Canal Visualizer")
        
        # 颜色定义
        self.colors = {
            'background': (15, 25, 35),      # 深蓝色背景
            'water': (45, 85, 125),          # 水色
            'wave': (65, 105, 145),          # 波浪色
            'boat': (139, 69, 19),           # 船色
            'text': (220, 220, 220),         # 文字色
            'accent': (255, 215, 0),         # 强调色
        }
        
        # 初始化字体
        pygame.font.init()
        self.font_small = pygame.font.Font(None, 16)
        self.font_medium = pygame.font.Font(None, 20)
        
        # 初始化背景波浪
        self._init_background_waves()
    
    def _init_background_waves(self):
        """初始化背景波浪"""
        self.background_waves = []
        for i in range(3):
            wave = {
                'amplitude': 8 + i * 3,
                'frequency': 0.02 + i * 0.01,
                'phase': i * np.pi / 3,
                'y_offset': self.height * 0.7 + i * 15,
                'speed': 0.5 + i * 0.2
            }
            self.background_waves.append(wave)
    
    def _audio_callback(self, indata, frames, time, status):
        """音频回调函数"""
        if status:
            print(f"Audio callback status: {status}")
        
        # 处理音频数据
        if indata.ndim > 1:
            # 立体声：取左声道
            audio_chunk = indata[:, 0].flatten()
        else:
            # 单声道
            audio_chunk = indata.flatten()
        
        try:
            self.audio_queue.put_nowait(audio_chunk)
        except queue.Full:
            # 丢弃最旧的数据
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio_chunk)
            except queue.Empty:
                pass
    
    def _analysis_thread_func(self):
        """音频分析线程"""
        while self.is_running:
            try:
                # 获取音频数据
                audio_chunk = self.audio_queue.get(timeout=0.1)
                
                # 分析音频
                events = self.analyzer.analyze_chunk(audio_chunk)
                
                # 更新音量显示
                rms = np.sqrt(np.mean(audio_chunk**2))
                volume_percent = min(100, rms * 1000)  # 放大显示
                self.root.after(0, lambda: self.volume_var.set(volume_percent))
                
                # 处理检测到的声音事件
                current_time = time.time()
                for event in events:
                    self._add_visual_element(event, current_time)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Analysis error: {e}")
                continue
    
    def _add_visual_element(self, event: SoundEvent, current_time: float):
        """添加可视化元素"""
        # 根据声音类型创建不同的可视化元素
        element = {
            'type': event.sound_type.name.lower(),
            'x': self.width - 50,  # 从右侧开始
            'y': self.height * 0.5 + np.random.uniform(-30, 30),
            'intensity': event.intensity,
            'timestamp': current_time,
            'age': 0,
            'speed': 50 + event.intensity * 50,  # 根据强度调整速度
            'color_intensity': int(255 * event.intensity)
        }
        
        self.visual_elements.append(element)
        
        # 限制元素数量
        if len(self.visual_elements) > 20:
            self.visual_elements.pop(0)
    
    def _update_visuals(self, dt: float):
        """更新可视化元素"""
        current_time = time.time()
        
        # 更新背景波浪
        for wave in self.background_waves:
            wave['phase'] += wave['speed'] * dt
        
        # 更新可视化元素
        elements_to_remove = []
        for i, element in enumerate(self.visual_elements):
            element['age'] = current_time - element['timestamp']
            element['x'] -= element['speed'] * dt
            
            # 移除超出屏幕或过旧的元素
            if element['x'] < -50 or element['age'] > 5.0:
                elements_to_remove.append(i)
        
        # 移除过期元素
        for i in reversed(elements_to_remove):
            self.visual_elements.pop(i)
    
    def _render(self):
        """渲染可视化"""
        # 清空屏幕
        self.screen.fill(self.colors['background'])
        
        # 绘制背景波浪
        self._render_background_waves()
        
        # 绘制可视化元素
        for element in self.visual_elements:
            self._render_element(element)
        
        # 绘制时间轴
        self._render_time_axis()
        
        # 更新显示
        pygame.display.flip()
    
    def _render_background_waves(self):
        """绘制背景波浪"""
        for wave in self.background_waves:
            points = []
            for x in range(0, self.width, 4):
                y = wave['y_offset'] + wave['amplitude'] * np.sin(
                    wave['frequency'] * x + wave['phase']
                )
                points.append((x, int(y)))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, self.colors['water'], False, points, 2)
    
    def _render_element(self, element):
        """绘制可视化元素"""
        x, y = int(element['x']), int(element['y'])
        intensity = element['intensity']
        age = element['age']
        
        # 根据年龄计算透明度
        alpha = max(0, 255 - int(age * 51))  # 5秒内淡出
        
        # 根据元素类型绘制不同形状
        element_type = element['type']
        
        if element_type == 'boat':
            # 绘制船形
            color = (*self.colors['boat'], alpha)
            size = int(10 + intensity * 15)
            pygame.draw.ellipse(self.screen, self.colors['boat'], 
                              (x-size//2, y-size//4, size, size//2))
        
        elif element_type == 'water':
            # 绘制水波纹
            radius = int(5 + intensity * 20 + age * 10)
            color = self.colors['wave']
            if radius < 50:
                pygame.draw.circle(self.screen, color, (x, y), radius, 2)
        
        elif element_type == 'bird':
            # 绘制鸟形
            color = self.colors['accent']
            size = int(8 + intensity * 12)
            # 简单的V形表示鸟
            points = [(x-size, y), (x, y-size//2), (x+size, y)]
            pygame.draw.lines(self.screen, color, False, points, 2)
        
        else:
            # 默认圆形
            radius = int(3 + intensity * 8)
            pygame.draw.circle(self.screen, self.colors['accent'], (x, y), radius)
    
    def _render_time_axis(self):
        """绘制时间轴"""
        # 绘制底部时间线
        y = self.height - 10
        pygame.draw.line(self.screen, self.colors['text'], (0, y), (self.width, y), 1)
        
        # 绘制时间刻度
        current_time = time.time()
        for i in range(0, self.width, 100):
            x = self.width - i
            if x >= 0:
                pygame.draw.line(self.screen, self.colors['text'], (x, y-3), (x, y+3), 1)
    
    def toggle_recording(self):
        """切换录音状态"""
        if not self.is_running:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        """开始录音和可视化"""
        if self.is_running:
            return
        
        self.is_running = True
        
        try:
            # 启动音频流
            self.stream = sd.InputStream(
                device=None,
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.window_samples,
                callback=self._audio_callback,
                dtype=np.float32
            )
            self.stream.start()
            
            # 启动分析线程
            self.analysis_thread = threading.Thread(target=self._analysis_thread_func, daemon=True)
            self.analysis_thread.start()
            
            # 更新UI
            self.start_button.config(text="停止")
            self.status_label.config(text="录音中...")
            
            print("Recording started")
            
        except Exception as e:
            print(f"Failed to start recording: {e}")
            self.is_running = False
            self.status_label.config(text=f"错误: {e}")
    
    def stop_recording(self):
        """停止录音"""
        if not self.is_running:
            return
        
        self.is_running = False
        
        # 停止音频流
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        
        # 更新UI
        self.start_button.config(text="开始")
        self.status_label.config(text="已停止")
        
        print("Recording stopped")
    
    def run(self):
        """运行主循环"""
        clock = pygame.time.Clock()
        last_time = time.time()
        
        def update_pygame():
            nonlocal last_time
            current_time = time.time()
            dt = current_time - last_time
            last_time = current_time
            
            # 更新和渲染
            self._update_visuals(dt)
            self._render()
            
            # 处理Pygame事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.root.quit()
                    return
            
            # 限制帧率
            clock.tick(30)
            
            # 继续更新
            self.root.after(33, update_pygame)  # 约30FPS
        
        # 开始更新循环
        self.root.after(100, update_pygame)
        
        # 处理窗口关闭
        def on_closing():
            self.stop_recording()
            pygame.quit()
            self.root.destroy()
        
        self.root.protocol("WM_DELETE_WINDOW", on_closing)
        
        # 启动GUI主循环
        self.root.mainloop()


def main():
    """主函数"""
    try:
        # 创建桌面小组件
        widget = CanalDesktopWidget(width=800, height=120)
        
        # 运行
        widget.run()
        
    except KeyboardInterrupt:
        print("\nProgram interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()