"""
Advanced Drowsiness Detection System v2.0
- Adaptive EAR Threshold (calibrates per user)
- Escalating Alert Levels (4 levels)
- Config-Driven System
- Modular Structure
- Developer/Debug Mode
"""

import cv2
import mediapipe as mp
from scipy.spatial import distance
import threading
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
import json
import os
from datetime import datetime
import sys
import numpy as np

try:
    import winsound
    has_winsound = True
except ImportError:
    has_winsound = False

try:
    import pyttsx3
    has_tts = True
except ImportError:
    has_tts = False


# ==================== CONFIG ====================
DEFAULT_CONFIG = {
    'eye_ar_thresh': 0.25,
    'consec_frames': 20,
    'calibration_frames': 90,
    'adaptive_threshold': True,
    'threshold_multiplier': 0.85,
    'alert_level_1_frames': 20,
    'alert_level_2_frames': 40,
    'alert_level_3_frames': 60,
    'alert_level_4_frames': 80,
    'enable_audio': True,
    'enable_tts': True,
    'camera_index': 0,
    'debug_mode': False,
}

def load_config():
    if os.path.exists('drowsiness_config.json'):
        try:
            with open('drowsiness_config.json', 'r') as f:
                config = json.load(f)
                return {**DEFAULT_CONFIG, **config}
        except:
            return DEFAULT_CONFIG.copy()
    return DEFAULT_CONFIG.copy()

def save_config(config):
    with open('drowsiness_config.json', 'w') as f:
        json.dump(config, f, indent=4)


# ==================== DETECTION LOGIC ====================
class DetectionLogic:
    def __init__(self, config):
        self.config = config
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        self.is_calibrating = False
        self.calibration_ears = []
        self.baseline_ear = None
        self.adaptive_threshold = None
        self.counter = 0
        self.current_alert_level = 0
        
    def eye_aspect_ratio(self, eye_points):
        A = distance.euclidean(eye_points[1], eye_points[5])
        B = distance.euclidean(eye_points[2], eye_points[4])
        C = distance.euclidean(eye_points[0], eye_points[3])
        return (A + B) / (2.0 * C)
    
    def start_calibration(self):
        self.is_calibrating = True
        self.calibration_ears = []
        self.baseline_ear = None
        self.adaptive_threshold = None
        return True
    
    def calibrate_frame(self, ear):
        if not self.is_calibrating:
            return False
        
        self.calibration_ears.append(ear)
        
        if len(self.calibration_ears) >= self.config['calibration_frames']:
            self.baseline_ear = np.mean(self.calibration_ears)
            self.adaptive_threshold = self.baseline_ear * self.config['threshold_multiplier']
            self.is_calibrating = False
            return True
        
        return False
    
    def get_threshold(self):
        if self.config['adaptive_threshold'] and self.adaptive_threshold:
            return self.adaptive_threshold
        return self.config['eye_ar_thresh']
    
    def process_frame(self, ear):
        threshold = self.get_threshold()
        
        if ear < threshold:
            self.counter += 1
        else:
            self.counter = 0
            self.current_alert_level = 0
            return 0
        
        if self.counter >= self.config['alert_level_4_frames']:
            self.current_alert_level = 4
        elif self.counter >= self.config['alert_level_3_frames']:
            self.current_alert_level = 3
        elif self.counter >= self.config['alert_level_2_frames']:
            self.current_alert_level = 2
        elif self.counter >= self.config['alert_level_1_frames']:
            self.current_alert_level = 1
        else:
            self.current_alert_level = 0
        
        return self.current_alert_level
    
    def reset(self):
        self.counter = 0
        self.current_alert_level = 0


# ==================== ALERT SYSTEM ====================
class AlertSystem:
    def __init__(self, config):
        self.config = config
        self.last_alert_level = 0
    
    def trigger_alert(self, level):
        if level > self.last_alert_level:
            self.last_alert_level = level
            message = self._execute_alert(level)
            return message
        return None
    
    def _execute_alert(self, level):
        if level == 1:
            self._beep(800, 100)
            return "⚠️ Level 1: Fatigue detected"
        elif level == 2:
            self._beep(1000, 200)
            return "🔔 Level 2: Drowsiness warning"
        elif level == 3:
            self._beep(1500, 300)
            return "🚨 Level 3: DROWSINESS ALERT!"
        elif level == 4:
            self._beep(1500, 500)
            self._speak("Wake up! You are falling asleep!")
            return "🆘 Level 4: CRITICAL DROWSINESS!"
        return None
    
    def _beep(self, freq, duration):
        if self.config['enable_audio'] and has_winsound:
            try:
                winsound.Beep(freq, duration)
            except:
                pass
    
    def _speak(self, text):
        if self.config['enable_tts'] and has_tts:
            def _async_speak():
                try:
                    engine = pyttsx3.init()
                    engine.setProperty('rate', 180)
                    engine.say(text)
                    engine.runAndWait()
                except:
                    pass
            threading.Thread(target=_async_speak, daemon=True).start()
    
    def reset(self):
        self.last_alert_level = 0


# ==================== UI ====================
class ModernButton(tk.Canvas):
    def __init__(self, parent, text, command, bg_color="#4A90E2", hover_color="#357ABD", 
                 text_color="white", width=200, height=40):
        super().__init__(parent, width=width, height=height, highlightthickness=0, bg=parent['bg'])
        
        self.bg_color = bg_color
        self.hover_color = hover_color
        self.command = command
        
        self.rect = self.create_rectangle(0, 0, width, height, fill=bg_color, outline="", width=0)
        self.text_id = self.create_text(width/2, height/2, text=text, fill=text_color, 
                                        font=("Segoe UI", 11, "bold"))
        
        self.bind("<Enter>", lambda e: self.itemconfig(self.rect, fill=self.hover_color))
        self.bind("<Leave>", lambda e: self.itemconfig(self.rect, fill=self.bg_color))
        self.bind("<Button-1>", lambda e: self.command() if self.command else None)
    
    def configure_text(self, text):
        self.itemconfig(self.text_id, text=text)


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Drowsiness Detection System v2.0")
        self.root.geometry("1200x900")
        
        self.colors = {
            'bg': '#1E1E2E', 'card': '#2A2A3E', 'accent': '#4A90E2',
            'success': '#50C878', 'danger': '#E74C3C', 'warning': '#F39C12',
            'text': '#E0E0E0', 'text_dim': '#A0A0A0', 'border': '#3A3A4E'
        }
        
        self.root.configure(bg=self.colors['bg'])
        
        self.config = load_config()
        self.detection = DetectionLogic(self.config)
        self.alerts = AlertSystem(self.config)
        
        self.is_running = False
        self.cap = None
        self.face_mesh = None
        self.no_face_counter = 0
        
        self.create_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def create_ui(self):
        # Header
        header = tk.Frame(self.root, bg=self.colors['bg'])
        header.pack(fill=tk.X, padx=20, pady=20)
        
        tk.Label(header, text="👁️ Drowsiness Detection v2.0", 
                bg=self.colors['bg'], fg=self.colors['text'],
                font=("Segoe UI", 20, "bold")).pack(side=tk.LEFT)
        
        self.debug_var = tk.BooleanVar(value=self.config['debug_mode'])
        tk.Checkbutton(header, text="Debug", variable=self.debug_var,
                      bg=self.colors['bg'], fg=self.colors['accent'],
                      command=self.toggle_debug).pack(side=tk.RIGHT)
        
        self.status_label = tk.Label(header, text="● Offline", 
                                     bg=self.colors['bg'], fg=self.colors['danger'],
                                     font=("Segoe UI", 11, "bold"))
        self.status_label.pack(side=tk.RIGHT, padx=20)
        
        # Main content
        main = tk.Frame(self.root, bg=self.colors['bg'])
        main.pack(fill=tk.BOTH, expand=True, padx=20)
        
        # Left: Video
        left = tk.Frame(main, bg=self.colors['card'])
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0,10))
        
        tk.Label(left, text="📹 Camera Feed", bg=self.colors['card'],
                fg=self.colors['text'], font=("Segoe UI", 12, "bold")).pack(pady=10)
        
        self.video_label = tk.Label(left, bg='black', width=640, height=480)
        self.video_label.pack(padx=10, pady=10)
        
        self.calibration_label = tk.Label(left, text="", bg=self.colors['card'],
                                          fg=self.colors['warning'], font=("Segoe UI", 11))
        self.calibration_label.pack()
        
        btn_frame = tk.Frame(left, bg=self.colors['card'])
        btn_frame.pack(pady=10)
        
        self.start_btn = ModernButton(btn_frame, "▶ Start", self.toggle_detection,
                                      bg_color=self.colors['success'])
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        ModernButton(btn_frame, "🔍 Test", self.test_camera,
                    bg_color=self.colors['accent'], width=120).pack(side=tk.LEFT)
        
        # Stats
        stats = tk.Frame(left, bg=self.colors['card'])
        stats.pack(fill=tk.X, pady=10, padx=10)
        
        self.ear_label = tk.Label(stats, text="EAR: 0.00", bg=self.colors['card'],
                                 fg=self.colors['text'], font=("Segoe UI", 14))
        self.ear_label.grid(row=0, column=0, padx=20, pady=5)
        
        self.frames_label = tk.Label(stats, text="Frames: 0", bg=self.colors['card'],
                                     fg=self.colors['text'], font=("Segoe UI", 14))
        self.frames_label.grid(row=0, column=1, padx=20, pady=5)
        
        self.alert_label = tk.Label(stats, text="Alert: 0", bg=self.colors['card'],
                                    fg=self.colors['text'], font=("Segoe UI", 14))
        self.alert_label.grid(row=1, column=0, padx=20, pady=5)
        
        self.face_label = tk.Label(stats, text="Face: No", bg=self.colors['card'],
                                   fg=self.colors['danger'], font=("Segoe UI", 14))
        self.face_label.grid(row=1, column=1, padx=20, pady=5)
        
        # Debug (hidden)
        self.debug_frame = tk.Frame(left, bg=self.colors['card'])
        self.debug_threshold = tk.Label(self.debug_frame, text="Threshold: 0.25",
                                       bg=self.colors['card'], fg=self.colors['warning'])
        self.debug_threshold.pack()
        
        self.debug_baseline = tk.Label(self.debug_frame, text="Baseline: N/A",
                                       bg=self.colors['card'], fg=self.colors['warning'])
        self.debug_baseline.pack()
        
        # Right: Settings & Log
        right = tk.Frame(main, bg=self.colors['card'], width=400)
        right.pack(side=tk.RIGHT, fill=tk.BOTH)
        
        tk.Label(right, text="⚙️ Settings", bg=self.colors['card'],
                fg=self.colors['text'], font=("Segoe UI", 12, "bold")).pack(pady=10)
        
        self.adaptive_var = tk.BooleanVar(value=self.config['adaptive_threshold'])
        tk.Checkbutton(right, text="🎯 Adaptive Threshold", variable=self.adaptive_var,
                      bg=self.colors['card'], fg=self.colors['text']).pack(anchor=tk.W, padx=20)
        
        self.audio_var = tk.BooleanVar(value=self.config['enable_audio'])
        tk.Checkbutton(right, text="🔊 Audio Alerts", variable=self.audio_var,
                      bg=self.colors['card'], fg=self.colors['text']).pack(anchor=tk.W, padx=20)
        
        self.tts_var = tk.BooleanVar(value=self.config['enable_tts'])
        tk.Checkbutton(right, text="🎤 Voice Warnings", variable=self.tts_var,
                      bg=self.colors['card'], fg=self.colors['text']).pack(anchor=tk.W, padx=20)
        
        ModernButton(right, "💾 Save Settings", self.save_settings,
                    width=350).pack(pady=20)
        
        tk.Label(right, text="📝 Alert Log", bg=self.colors['card'],
                fg=self.colors['text'], font=("Segoe UI", 12, "bold")).pack(pady=10)
        
        self.log_text = tk.Text(right, height=20, bg='#1a1a2e', fg=self.colors['text'],
                               font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=10)
        
        ModernButton(right, "🗑️ Clear Log", self.clear_log,
                    bg_color=self.colors['danger'], width=350).pack(pady=10)
    
    def toggle_debug(self):
        if self.debug_var.get():
            self.debug_frame.pack(pady=10)
        else:
            self.debug_frame.pack_forget()
    
    def log(self, msg):
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END)
    
    def clear_log(self):
        self.log_text.delete(1.0, tk.END)
    
    def test_camera(self):
        try:
            test_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == 'win32' else 0)
            if test_cap.isOpened():
                ret, _ = test_cap.read()
                test_cap.release()
                messagebox.showinfo("Test", "Camera OK!" if ret else "Camera opened but no frame")
            else:
                messagebox.showerror("Test", "Cannot open camera")
        except Exception as e:
            messagebox.showerror("Test", str(e))
    
    def save_settings(self):
        self.config['adaptive_threshold'] = self.adaptive_var.get()
        self.config['enable_audio'] = self.audio_var.get()
        self.config['enable_tts'] = self.tts_var.get()
        self.config['debug_mode'] = self.debug_var.get()
        save_config(self.config)
        messagebox.showinfo("Settings", "Saved!")
    
    def toggle_detection(self):
        if not self.is_running:
            self.start_detection()
        else:
            self.stop_detection()
    
    def start_detection(self):
        mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == 'win32' else 0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.detection.reset()
        self.alerts.reset()
        
        if self.adaptive_var.get():
            self.detection.start_calibration()
        
        self.is_running = True
        self.start_btn.configure_text("⏸ Stop")
        self.status_label.config(text="● Online", fg=self.colors['success'])
        self.log("✅ Detection started")
        
        self.detect_loop()
    
    def stop_detection(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        if self.face_mesh:
            self.face_mesh.close()
        
        self.start_btn.configure_text("▶ Start")
        self.status_label.config(text="● Offline", fg=self.colors['danger'])
        self.video_label.config(image='')
        self.log("⏹ Detection stopped")
    
    def detect_loop(self):
        if not self.is_running:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            self.stop_detection()
            return
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        if results.multi_face_landmarks:
            self.face_label.config(text="Face: Yes", fg=self.colors['success'])
            self.no_face_counter = 0
            
            for face in results.multi_face_landmarks:
                h, w, _ = frame.shape
                
                left_eye = [(int(face.landmark[i].x * w), int(face.landmark[i].y * h)) 
                           for i in self.detection.LEFT_EYE]
                right_eye = [(int(face.landmark[i].x * w), int(face.landmark[i].y * h)) 
                            for i in self.detection.RIGHT_EYE]
                
                left_ear = self.detection.eye_aspect_ratio(left_eye)
                right_ear = self.detection.eye_aspect_ratio(right_eye)
                ear = (left_ear + right_ear) / 2.0
                
                for pt in left_eye + right_eye:
                    cv2.circle(frame, pt, 2, (0, 255, 0), -1)
                
                self.ear_label.config(text=f"EAR: {ear:.3f}")
                
                # Calibration
                if self.detection.is_calibrating:
                    done = self.detection.calibrate_frame(ear)
                    progress = len(self.detection.calibration_ears)
                    total = self.config['calibration_frames']
                    self.calibration_label.config(text=f"🎯 Calibrating... {progress}/{total}")
                    
                    if done:
                        self.calibration_label.config(text="✅ Calibration complete!")
                        self.log(f"Calibrated! Baseline: {self.detection.baseline_ear:.3f}, "
                                f"Threshold: {self.detection.adaptive_threshold:.3f}")
                        self.root.after(2000, lambda: self.calibration_label.config(text=""))
                else:
                    self.calibration_label.config(text="")
                
                # Detection
                alert_level = self.detection.process_frame(ear)
                self.frames_label.config(text=f"Frames: {self.detection.counter}")
                self.alert_label.config(text=f"Alert: {alert_level}")
                
                if alert_level > 0:
                    msg = self.alerts.trigger_alert(alert_level)
                    if msg:
                        self.log(msg)
                    
                    colors = {1: (255, 255, 0), 2: (255, 165, 0), 3: (255, 0, 0), 4: (255, 0, 0)}
                    cv2.putText(frame, f"ALERT LEVEL {alert_level}!", (10, 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, colors[alert_level], 2)
                
                # Debug info
                if self.debug_var.get():
                    self.debug_threshold.config(text=f"Threshold: {self.detection.get_threshold():.3f}")
                    baseline = self.detection.baseline_ear if self.detection.baseline_ear else "N/A"
                    self.debug_baseline.config(text=f"Baseline: {baseline}")
                
                cv2.putText(frame, f"EAR: {ear:.2f}", (10, 470),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            self.face_label.config(text="Face: No", fg=self.colors['danger'])
            self.no_face_counter += 1
            
            if self.no_face_counter > 30:
                overlay = frame.copy()
                alpha = 0.5 if (self.no_face_counter // 15) % 2 == 0 else 0.3
                overlay[:] = (0, 0, 255)
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                cv2.putText(frame, "NO FACE DETECTED", (120, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        
        # Display
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        
        self.root.after(10, self.detect_loop)
    
    def on_closing(self):
        self.stop_detection()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()