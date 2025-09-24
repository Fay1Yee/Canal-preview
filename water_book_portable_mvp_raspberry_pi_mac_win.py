"""
WaterBook Portable — 3‑column MVP (runs on Mac/Win, later swap adapters for RPi)

Dependencies (install once):
  pip install pygame numpy scipy sounddevice soundfile opencv-python

Run:
  python waterbook_portable.py

Keyboard controls (simulating joystick + button):
  Space  : Start/Pause recording
  Enter  : End recording -> Review/Export
  1/2/3  : Mode = Omni / Focus / Sweep
  Arrows : Aim Yaw/Pitch (←/→, ↑/↓)
  Z / X  : Zoom - / + (0..2)
  A / S  : Audio input gain - / + (software gain)
  Tab    : Toggle camera on/off
  Esc    : Quit

Notes:
- This MVP runs without GPIO. On Raspberry Pi, replace adapters for GPIO & ALSA if needed.
- Camera slicer captures keyframes (every 2–3s on sound peaks). If no camera, it gracefully degrades.
- Exports: sessions/YYYYMMDD_HHMMSS/{cover.png, raw.wav, meta.json}

Author: Faye+ChatGPT
"""

import os, sys, time, json, math, threading, queue, datetime
from dataclasses import dataclass, asdict

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import get_window

import pygame

# Try to import OpenCV for camera; if unavailable, we still run
try:
    import cv2
    CV2_OK = True
except Exception:
    CV2_OK = False

# ------------------------------ Config ------------------------------
W, H = 1280, 720                 # Window size (16:9)
FPS = 60                         # Target framerate
SAMPLE_RATE = 16000              # Audio sample rate
BLOCK = 1024                     # Audio block size
SPEC_BINS = 128                  # Mel-ish bins for simple spectrogram
SLICE_INTERVAL = 2.0             # seconds min between camera slices
PEAK_THRESH = 0.08               # energy threshold for peak capture

LEFT_W, MID_W, RIGHT_W = 0.28, 0.44, 0.28  # column widths

# Colors
C_BG = (8, 10, 12)
C_DIM = (110, 120, 130)
C_TXT = (230, 234, 238)
C_ACC = (120, 200, 255)
C_WARN = (255, 130, 110)

# ------------------------------ Utilities ------------------------------
def now_sid():
    return datetime.datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

@dataclass
class AimState:
    mode: str = "omni"           # omni | focus | sweep
    yaw: float = 0.0             # degrees -90..+90
    pitch: float = 0.0           # degrees -20..+35
    zoom: int = 0                # 0..2

@dataclass
class SessionMeta:
    session_id: str
    duration_ms: int
    device: str = "portable-mvp"
    aim_samples: list = None
    labels_major: list = None
    onomatopoeia: list = None
    slices: list = None
    style: str = "ink_mortise"
    export: dict = None

# ------------------------------ Audio Recorder ------------------------------
class AudioRecorder:
    def __init__(self, rate=SAMPLE_RATE, block=BLOCK):
        self.rate = rate
        self.block = block
        self.q = queue.Queue()
        self.stream = None
        self.frames = []
        self.running = False
        self.level = 0.0
        self.software_gain = 1.0

    def _cb(self, indata, frames, time_info, status):
        if status:
            # print(status)
            pass
        data = indata.copy().astype(np.float32) * self.software_gain
        self.level = float(np.clip(np.abs(data).mean()*4.0, 0, 1))  # crude level
        self.q.put(data)

    def start(self):
        if self.running: return
        self.frames = []
        self.stream = sd.InputStream(samplerate=self.rate, channels=1, blocksize=self.block, callback=self._cb)
        self.stream.start()
        self.running = True

    def read(self):
        try:
            data = self.q.get(timeout=0.1)
            self.frames.append(data)
            return data
        except queue.Empty:
            return None

    def stop(self):
        if not self.running: return
        self.stream.stop(); self.stream.close(); self.stream = None
        self.running = False
        if len(self.frames)>0:
            return np.concatenate(self.frames, axis=0).flatten()
        return np.zeros((0,1), dtype=np.float32)

# ------------------------------ Camera Slicer ------------------------------
class CameraSlicer:
    def __init__(self, enable=True):
        self.enable = enable and CV2_OK
        self.cap = None
        self.last_slice_t = 0
        self.slices = []  # list of (t_ms, filename)
        self.frame = None
        if self.enable:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self.enable = False

    def update(self):
        if not self.enable: return None
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.frame

    def maybe_slice(self, base_dir, t_ms, energy, in_center=True):
        # Capture slice when energy peak and interval elapsed
        now = time.time()
        if (now - self.last_slice_t) < SLICE_INTERVAL: return None
        if energy < PEAK_THRESH: return None
        if self.frame is None: return None
        os.makedirs(base_dir, exist_ok=True)
        fn = os.path.join(base_dir, f"slice_{int(t_ms)}.png")
        # save frame scaled down
        img = cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        scale = 480.0 / max(h, w)
        img2 = cv2.resize(img, (int(w*scale), int(h*scale)))
        cv2.imwrite(fn, img2)
        self.slices.append({"t_ms": int(t_ms), "frame": os.path.basename(fn), "in_center": bool(in_center)})
        self.last_slice_t = now
        return fn

    def release(self):
        if self.cap is not None:
            self.cap.release()

# ------------------------------ Simple Visual Mapper ------------------------------
class VisualMapper:
    def __init__(self, rate=SAMPLE_RATE, block=BLOCK):
        self.rate = rate
        self.block = block
        self.window = get_window('hann', block, fftbins=True).astype(np.float32)
        self.spec_img = np.zeros((SPEC_BINS, 400), dtype=np.float32)
        self.tags = []   # rolling tags
        self.phones = [] # onomatopoeia rolling

    def step(self, samples):
        if samples is None: return 0.0, []
        x = samples.flatten()
        xw = x * self.window[:len(x)] if len(x)>=len(self.window) else np.pad(x, (0, len(self.window)-len(x))) * self.window
        mag = np.abs(np.fft.rfft(xw))
        # crude mel-ish grouping by log spacing
        freqs = np.linspace(0, self.rate/2, len(mag))
        edges = np.geomspace(50, self.rate/2, SPEC_BINS+1)
        bins = []
        for i in range(SPEC_BINS):
            m = mag[(freqs>=edges[i]) & (freqs<edges[i+1])]
            bins.append(m.mean() if len(m)>0 else 0.0)
        col = np.array(bins, dtype=np.float32)
        col = np.log1p(col)
        col = (col - col.min()) / (col.ptp()+1e-6)
        # scroll image
        self.spec_img = np.roll(self.spec_img, -1, axis=1)
        self.spec_img[:, -1] = col
        energy = float(np.clip(np.mean(np.abs(x))*4.0, 0, 1))
        # Tag inference (toy):
        low = col[:int(SPEC_BINS*0.15)].mean()
        mid = col[int(SPEC_BINS*0.2):int(SPEC_BINS*0.6)].mean()
        hi  = col[int(SPEC_BINS*0.7):].mean()
        tags = []
        if low>0.55: tags.append("boat_engine")
        if mid>0.55: tags.append("waterflow")
        if hi>0.55:  tags.append("birdsong")
        if energy<0.12 and (low+mid+hi)<0.6: tags.append("wind")
        # map to onomatopoeia (keep small list)
        phones = []
        if "boat_engine" in tags: phones.append("wu-u")
        if "waterflow" in tags:   phones.append("hua-la")
        if "birdsong" in tags:    phones.append("zhi-zhi")
        if "wind" in tags:        phones.append("hu-u")
        self.tags = tags
        self.phones = phones
        return energy, tags

# ------------------------------ App ------------------------------
class WaterBookPortable:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("WaterBook Portable — MVP")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 22)
        self.font_big = pygame.font.SysFont("Arial", 34)

        self.audio = AudioRecorder()
        self.cam = CameraSlicer(True)
        self.mapper = VisualMapper()
        self.aim = AimState()

        self.state = "idle"   # idle, pre, rec, review, export
        self.t0 = 0.0
        self.elapsed = 0.0
        self.session_dir = None
        self.aim_log = []
        self.wave_all = None
        self.major_labels = []
        self.phones = []

        self.capture_on = True and CV2_OK

    def run(self):
        while True:
            dt = self.clock.tick(FPS)/1000.0
            self.handle_events()
            if self.state == "idle":
                self.draw_idle()
            elif self.state == "pre":
                self.draw_pre()
            elif self.state == "rec":
                self.step_rec()
                self.draw_rec()
            elif self.state == "review":
                self.draw_review()
            elif self.state == "export":
                self.draw_export()
            pygame.display.flip()

    # ------------------ State helpers ------------------
    def start_pre(self):
        self.state = "pre"
        self.pre_start = time.time()

    def start_rec(self):
        self.state = "rec"
        self.session_dir = os.path.join("sessions", time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.session_dir, exist_ok=True)
        self.audio.start()
        self.t0 = time.time()
        self.aim_log = []
        self.mapper = VisualMapper()  # reset spectrogram

    def stop_rec(self):
        wav = self.audio.stop()
        self.wave_all = wav
        self.state = "review"

    def confirm_export(self):
        sid = os.path.basename(self.session_dir)
        meta = SessionMeta(
            session_id=sid,
            duration_ms=int(len(self.wave_all)/SAMPLE_RATE*1000),
            aim_samples=self.aim_log,
            labels_major=self.major_labels,
            onomatopoeia=self.phones,
            slices=self.cam.slices,
            style="ink_mortise",
            export={}
        )
        # Save audio (WAV)
        wav_path = os.path.join(self.session_dir, "raw.wav")
        try:
            sf.write(wav_path, self.wave_all, SAMPLE_RATE)
            meta.export["audio_wav"] = "raw.wav"
        except Exception as e:
            print("Audio save error:", e)
        # Cover: dump current frame buffer
        cover_path = os.path.join(self.session_dir, "cover.png")
        pygame.image.save(self.screen, cover_path)
        meta.export["cover_png"] = "cover.png"
        # Meta
        with open(os.path.join(self.session_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(asdict(meta), f, ensure_ascii=False, indent=2)
        self.state = "idle"

    # ------------------ Event handling ------------------
    def handle_events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.cleanup(); sys.exit(0)
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    self.cleanup(); sys.exit(0)
                if self.state in ("idle", "review"):
                    if e.key == pygame.K_SPACE:
                        self.start_pre()
                if self.state == "pre":
                    if e.key == pygame.K_SPACE:
                        self.start_rec()
                if self.state == "rec":
                    if e.key == pygame.K_SPACE:
                        # pause / resume not implemented for simplicity; could toggle
                        pass
                    if e.key == pygame.K_RETURN:
                        self.stop_rec()
                if self.state == "review":
                    if e.key == pygame.K_RETURN:
                        self.confirm_export()
                # Modes 1/2/3
                if e.key == pygame.K_1: self.aim.mode = "omni"
                if e.key == pygame.K_2: self.aim.mode = "focus"
                if e.key == pygame.K_3: self.aim.mode = "sweep"
                # Zoom
                if e.key == pygame.K_z: self.aim.zoom = max(0, self.aim.zoom-1)
                if e.key == pygame.K_x: self.aim.zoom = min(2, self.aim.zoom+1)
                # Gain
                if e.key == pygame.K_a: self.audio.software_gain = max(0.25, self.audio.software_gain-0.1)
                if e.key == pygame.K_s: self.audio.software_gain = min(4.0, self.audio.software_gain+0.1)
                # Camera toggle
                if e.key == pygame.K_TAB: self.capture_on = not self.capture_on

        # Continuous keys for aim
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:  self.aim.yaw = max(-90, self.aim.yaw-60/FPS)
        if keys[pygame.K_RIGHT]: self.aim.yaw = min( 90, self.aim.yaw+60/FPS)
        if keys[pygame.K_UP]:    self.aim.pitch = min( 35, self.aim.pitch+40/FPS)
        if keys[pygame.K_DOWN]:  self.aim.pitch = max(-20, self.aim.pitch-40/FPS)

    # ------------------ Drawing ------------------
    def draw_idle(self):
        self.screen.fill(C_BG)
        cx = W//2
        txts = [
            "WaterBook Portable — MVP",
            "Space: 预监听/开始录制   Enter: 导出/确认",
            "1/2/3: 全向/聚焦/扫描   Arrows: 指向   Z/X: 束宽   A/S: 增益",
            f"Camera: {'ON' if self.capture_on else 'OFF'}  (Tab 切换)",
        ]
        self._draw_center_text(txts, y=W*0.02)
        self._draw_footer_help()

    def draw_pre(self):
        self.screen.fill(C_BG)
        remain = max(0, 3 - int(time.time()-self.pre_start))
        self._draw_center_text(["预监听…", f"按 Space 开始（{remain}s）"], y=80)
        self._draw_layout_frames()
        # Draw mic level bar
        pygame.draw.rect(self.screen, C_DIM, (40, H-60, W-80, 20), 2)
        pygame.draw.rect(self.screen, C_ACC, (42, H-58, int((W-84)*self.audio.level), 16))

    def step_rec(self):
        # audio
        data = self.audio.read()
        energy, tags = self.mapper.step(data)
        # camera
        if self.capture_on:
            self.cam.update()
        t_ms = (time.time()-self.t0)*1000
        # log aim sample every ~120ms
        if len(self.aim_log)==0 or (t_ms - self.aim_log[-1]["t_ms"])>120:
            self.aim_log.append({"t_ms": int(t_ms), "yaw": round(self.aim.yaw,1), "pitch": round(self.aim.pitch,1), "zoom": self.aim.zoom, "mode": self.aim.mode})
        # keyframe capture on peaks
        if self.capture_on:
            in_center = True  # since we simulate, mark True; later compute by yaw/pitch cone
            self.cam.maybe_slice(self.session_dir, t_ms, energy, in_center)
        # store tags/phones (major)
        if tags:
            for t in tags:
                if t not in self.major_labels:
                    self.major_labels.append(t)
        self.phones = self.mapper.phones

    def draw_rec(self):
        self.screen.fill(C_BG)
        self._draw_layout_frames()
        # Left: spectrogram
        lw = int(W*LEFT_W); mw = int(W*MID_W); rw = W-lw-mw
        left_rect = pygame.Rect(0, 0, lw, H)
        spec = self.mapper.spec_img
        spec_rgb = np.uint8(np.repeat(spec[:, :, None]*255, 3, axis=2))
        surf = pygame.surfarray.make_surface(np.flipud(spec_rgb).swapaxes(0,1))
        surf = pygame.transform.smoothscale(surf, (lw-20, H-120))
        self.screen.blit(surf, (10, 10))
        # left HUD: level and aim gain bar
        pygame.draw.rect(self.screen, C_DIM, (10, H-100, lw-20, 16), 1)
        pygame.draw.rect(self.screen, C_ACC, (12, H-98, int((lw-24)*self.audio.level), 12))
        self._draw_text(f"Mode: {self.aim.mode}  Zoom:{self.aim.zoom}  Gain:{self.audio.software_gain:.1f}", 14, (10, H-76), C_TXT)

        # Middle: tags + onomatopoeia simple visualization
        mid_rect = pygame.Rect(lw, 0, mw, H)
        pygame.draw.rect(self.screen, (18,22,26), mid_rect)
        # particles as circles driven by energy
        energy = self.audio.level
        n = int(80 + 320*energy)
        rng = np.random.default_rng(42)
        for i in range(n):
            x = lw + rng.random()*(mw-10)
            y = 20 + rng.random()*(H-40)
            r = 1 + int(rng.random()*3 + 3*energy)
            pygame.draw.circle(self.screen, (30+int(120*energy),120,200), (int(x), int(y)), r, 0)
        # tags & phones
        tag_str = " | ".join(self.mapper.tags) if self.mapper.tags else "listening…"
        phone_str = ", ".join(self.mapper.phones) if self.mapper.phones else ""
        self._draw_text(tag_str, 26, (lw+20, 18), C_TXT)
        self._draw_text(phone_str, 24, (lw+20, 50), (200,230,200))

        # Right: camera + slices grid (上中下三行布局)
        right_rect = pygame.Rect(lw+mw, 0, rw, H)
        pygame.draw.rect(self.screen, (16,16,18), right_rect)
        
        # 上行：摄像头预览 (占右栏高度的40%)
        top_h = int(H * 0.4)
        top_box = pygame.Rect(lw+mw+10, 10, rw-20, top_h-20)
        if self.capture_on and self.cam.frame is not None:
            f = self.cam.frame
            fh, fw = f.shape[:2]
            scale = min(top_box.w/fw, top_box.h/fh)
            img = pygame.surfarray.make_surface(np.rot90(f))
            img = pygame.transform.smoothscale(img, (int(fw*scale), int(fh*scale)))
            self.screen.blit(img, (top_box.centerx - img.get_width()//2, top_box.centery - img.get_height()//2))
        pygame.draw.rect(self.screen, C_DIM, top_box, 1)
        
        # 中行：图像切片缩略图 (占右栏高度的35%)
        mid_h = int(H * 0.35)
        mid_y = top_h + 5
        mid_box = pygame.Rect(lw+mw+10, mid_y, rw-20, mid_h-10)
        pygame.draw.rect(self.screen, (20,20,22), mid_box, 1)
        
        # 显示最近的图像切片
        thumb_h = 60
        x0 = lw+mw+15
        y0 = mid_y + 10
        cols = max(1, (rw-30) // 70)  # 计算每行可放置的缩略图数量
        
        for i, s in enumerate(self.cam.slices[-12:]):  # 显示最近12张
            if i >= cols * 3:  # 最多显示3行
                break
            try:
                img = pygame.image.load(os.path.join(self.session_dir, s["frame"]))
                scale = thumb_h / img.get_height()
                img2 = pygame.transform.smoothscale(img, (int(img.get_width()*scale), thumb_h))
                
                col = i % cols
                row = i // cols
                x = x0 + col * 70
                y = y0 + row * 65
                
                if y + thumb_h <= mid_y + mid_h - 15:  # 确保不超出边界
                    self.screen.blit(img2, (x, y))
            except Exception:
                pass
        
        # 下行：状态信息和控制提示 (占右栏高度的25%)
        bottom_y = top_h + mid_h + 5
        bottom_h = H - bottom_y - 10
        bottom_box = pygame.Rect(lw+mw+10, bottom_y, rw-20, bottom_h)
        pygame.draw.rect(self.screen, (12,12,14), bottom_box, 1)
        
        # 显示切片统计信息
        slice_count = len(self.cam.slices)
        self._draw_text(f"已捕获: {slice_count} 张", 16, (lw+mw+15, bottom_y+10), C_TXT)
        self._draw_text(f"相机: {'开启' if self.capture_on else '关闭'}", 16, (lw+mw+15, bottom_y+35), C_ACC if self.capture_on else C_DIM)

        # Recording timer
        t = time.time()-self.t0
        self._draw_text(f"REC {t:05.1f}s  (Enter 结束)", 22, (W-300, H-34), C_WARN)

    def draw_review(self):
        self.screen.fill(C_BG)
        self._draw_layout_frames()
        lines = [
            "回看/导出",
            f"长度: {len(self.wave_all)/SAMPLE_RATE:.1f}s  标签: {', '.join(self.major_labels) if self.major_labels else '-'}",
            f"拟声词: {', '.join(self.phones) if self.phones else '-'}",
            "按 Enter 导出并返回，Space 重新录制"
        ]
        self._draw_center_text(lines, y=60)

    def draw_export(self):
        self.screen.fill(C_BG)
        self._draw_center_text(["导出中…"], y=100)

    # ------------------ UI helpers ------------------
    def _draw_text(self, txt, size, pos, col=C_TXT):
        f = pygame.font.SysFont("Arial", size)
        surf = f.render(txt, True, col)
        self.screen.blit(surf, pos)

    def _draw_center_text(self, lines, y=40):
        yy = y
        for L in lines:
            surf = self.font_big.render(L, True, C_TXT)
            self.screen.blit(surf, (W//2 - surf.get_width()//2, yy))
            yy += surf.get_height()+16

    def _draw_layout_frames(self):
        lw = int(W*LEFT_W); mw = int(W*MID_W); rw = W-lw-mw
        pygame.draw.rect(self.screen, (20,24,28), (0,0,lw,H))
        pygame.draw.rect(self.screen, (18,22,26), (lw,0,mw,H))
        pygame.draw.rect(self.screen, (16,16,18), (lw+mw,0,rw,H))
        # column titles
        self._draw_text("频谱 Spectrogram", 18, (12, 12), C_DIM)
        self._draw_text("可视化+标签 Visualization", 18, (lw+12, 12), C_DIM)
        self._draw_text("影像切片 Camera Slices", 18, (lw+mw+12, 12), C_DIM)
        # aim fan overlay on right live view
        # (for MVP, show mode/zoom as text)
        self._draw_text(f"Mode:{self.aim.mode}  Yaw:{self.aim.yaw:.0f}° Pitch:{self.aim.pitch:.0f}° Zoom:{self.aim.zoom}", 16, (W-420, 40), C_TXT)

    def _draw_footer_help(self):
        helpbar = "Space 预监听/录制  |  Enter 导出/确认  |  1/2/3 模式  |  ←→↑↓ 指向  |  Z/X 束宽  |  A/S 增益  |  Tab 相机"
        self._draw_text(helpbar, 18, (20, H-30), C_DIM)

    def cleanup(self):
        try:
            self.cam.release()
        except Exception:
            pass

# ------------------------------ Main ------------------------------
if __name__ == "__main__":
    os.makedirs("sessions", exist_ok=True)
    app = WaterBookPortable()
    app.run()
