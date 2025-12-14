"""
Advanced Drowsiness Detection System v2.0
- Adaptive EAR Threshold (calibrates per user)
- Micro-Sleep Detection (Alert 4)
- Escalating Alert Levels (Alerts 3 & 4 implemented)
- Config-Driven System
- Modular Structure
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
import time

try:
    # Required for playing sounds on Windows
    import winsound
    has_winsound = True
except ImportError:
    has_winsound = False

try:
    # Required for Text-to-Speech warnings
    import pyttsx3
    has_tts = True
except ImportError:
    has_tts = False


# ==================== CONFIG ====================
DEFAULT_CONFIG = {
    'eye_ar_thresh': 0.25,
    'consec_frames': 20,
    'enable_audio': True,
    'enable_tts': True,
    'camera_index': 0,
    'debug_mode': False,
    
    # --- ADAPTIVE/ADVANCED DETECTION SETTINGS ---
    'adaptive_ear_enabled': True,       # Toggle adaptive feature
    'calibration_frames': 90,           # ~3 seconds at 30 FPS
    'threshold_multiplier': 0.82,       # EAR threshold will be Baseline * 0.82
    'microsleep_duration_sec': 1.8,     # Alert 4 if eyes closed this long
    'blink_rate_window_sec': 60,        # Analyze blinks over 60 seconds (for Alerts 1 & 2)
    'blink_rate_warning_bpm': 10,       # Warning if BPM drops below 10 (for Alert 1)
}

def load_config():
    """Loads configuration from JSON or returns default config."""
    if os.path.exists('drowsiness_config.json'):
        try:
            with open('drowsiness_config.json', 'r') as f:
                config = json.load(f)
                # Merge loaded config with defaults to ensure all keys exist
                return {**DEFAULT_CONFIG, **config} 
        except:
            return DEFAULT_CONFIG.copy()
    return DEFAULT_CONFIG.copy()

def save_config(config):
    """Saves the current configuration to JSON file."""
    with open('drowsiness_config.json', 'w') as f:
        json.dump(config, f, indent=4)

# ==================== DETECTION LOGIC ====================
class DetectionLogic:
    def __init__(self, config):
        self.config = config
        # Mediapipe indices for the 6 points defining the eyes
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        self.reset()

    def reset(self):
        """Reset all state variables for a fresh start."""
        self.counter = 0 # Frame counter for Alert 3
        
        # Adaptive EAR State
        self.is_calibrating = False
        self.calibration_ears = []
        self.baseline_ear = None
        self.adaptive_threshold = None
        
        # Blink & Micro-sleep State
        self.is_eyes_closed = False
        self.closed_start_time = None
        self.blink_timestamps = []
        self.last_blink_warning_time = 0
        self.last_microsleep_alert = 0 # Throttle Alert 4
        
    def eye_aspect_ratio(self, eye_points):
        """Calculate Eye Aspect Ratio (EAR)."""
        A = distance.euclidean(eye_points[1], eye_points[5])
        B = distance.euclidean(eye_points[2], eye_points[4])
        C = distance.euclidean(eye_points[0], eye_points[3])
        return (A + B) / (2.0 * C)
    
    # --- ADAPTIVE EAR METHODS ---
    
    def start_calibration(self):
        """Starts the calibration phase."""
        self.is_calibrating = True
        self.calibration_ears = []
        
    def calibrate_frame(self, ear):
        """Collects EAR values and calculates the baseline when enough frames are gathered."""
        if not self.is_calibrating:
            return False
        
        self.calibration_ears.append(ear)
        
        if len(self.calibration_ears) >= self.config['calibration_frames']:
            # Calculate baseline and new adaptive threshold
            self.baseline_ear = np.mean(self.calibration_ears)
            
            # Apply multiplier and ensure the threshold isn't set ridiculously low
            adaptive_target = self.baseline_ear * self.config['threshold_multiplier']
            self.adaptive_threshold = max(adaptive_target, self.config['eye_ar_thresh'])
            
            self.is_calibrating = False
            return True
        return False
        
    def get_threshold(self):
        """Returns adaptive threshold if enabled and calculated, otherwise fixed value."""
        if self.config['adaptive_ear_enabled'] and self.adaptive_threshold:
            return self.adaptive_threshold
        return self.config['eye_ar_thresh']
        
    # --- CORE DETECTION METHODS ---

    def get_blink_rate(self):
        # Placeholder for Alert 1 and 2 logic (to be implemented next)
        return 0, 0 

    def process_frame(self, ear):
        """
        The central detection method. Manages frame counter, micro-sleep timer,
        and returns the highest active alert level.
        """
        current_threshold = self.get_threshold()
        current_time = time.time()
        
        # --- Micro-sleep and Standard Drowsiness Check (Alerts 3 & 4) ---
        if ear < current_threshold:
            
            # 1. Check for Alert Level 4 (Micro-sleep)
            if not self.is_eyes_closed:
                # Eyes just closed, start timing
                self.is_eyes_closed = True
                self.closed_start_time = current_time
            
            if self.is_eyes_closed and self.closed_start_time is not None:
                duration = current_time - self.closed_start_time
                if duration >= self.config['microsleep_duration_sec']:
                    # Micro-sleep detected. 
                    self.counter = 0 # Reset counter for Alert 3
                    
                    # Throttle Alert 4 to once every 3 seconds
                    if current_time - self.last_microsleep_alert > 3:
                        self.last_microsleep_alert = current_time
                        return 4
                        
            # 2. Check for Alert Level 3 (Standard Drowsiness)
            self.counter += 1
            if self.counter >= self.config['consec_frames']:
                return 3
                
        else: # Eyes are open (EAR >= threshold)
            # Blink registration logic goes here (Alerts 1 & 2 logic) - TBD
            
            # Reset states
            self.is_eyes_closed = False
            self.closed_start_time = None
            self.counter = 0

        # Blink rate alerts will be checked here later.
        return 0


# ==================== ALERT SYSTEM ====================
class AlertSystem:
    def __init__(self, config):
        self.config = config
        self.last_alert_level = 0
    
    def trigger_alert(self, level):
        """Triggers the highest level alert and returns a message."""
        if level > self.last_alert_level:
            self.last_alert_level = level
            message = self._execute_alert(level)
            return message
        return None
    
    def _execute_alert(self, level):
        """Internal method to execute the specific alert actions."""
        if level == 1:
            self._beep(800, 100)
            return "⚠️ Level 1: Fatigue detected (Low Blink Rate)"
        elif level == 2:
            self._beep(1000, 200)
            return "🔔 Level 2: Drowsiness warning (Standard Blink Rate)"
        elif level == 3:
            self._beep(1500, 300)
            return "🚨 Level 3: DROWSINESS ALERT! (Sustained Closure)"
        elif level == 4:
            self._beep(1500, 500)
            self._speak("Wake up! You are falling asleep!")
            return "🆘 Level 4: CRITICAL DROWSINESS (Micro-Sleep)!"
        return None
    
    def _beep(self, freq, duration):
        """Plays a system beep if enabled and available."""
        if self.config['enable_audio'] and has_winsound:
            try:
                winsound.Beep(freq, duration)
            except:
                pass
    
    def _speak(self, text):
        """Uses TTS to announce a warning if enabled and available."""
        if self.config['enable_tts'] and has_tts:
            def _async_speak():
                try:
                    engine = pyttsx3.init()
                    engine.setProperty('rate', 180)
                    engine.say(text)
                    engine.runAndWait()
                except:
                    pass
            # Run TTS in a separate thread to avoid blocking the main UI loop
            threading.Thread(target=_async_speak, daemon=True).start()
    
    def reset(self):
        """Resets the alert state."""
        self.last_alert_level = 0


# ==================== UI ====================
class ModernButton(tk.Canvas):
    """Custom button using a canvas for modern look and hover effects."""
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
        """Allows dynamic changing of the button text."""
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
        self.detection_logic = DetectionLogic(self.config)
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
        
        self.debug_var = tk.BooleanVar(value=self.config.get('debug_mode', False))
        tk.Checkbutton(header, text="Debug", variable=self.debug_var,
                      bg=self.colors['bg'], fg=self.colors['accent'],
                      selectcolor=self.colors['card'], command=self.toggle_debug).pack(side=tk.RIGHT)
        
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
        
        # Debug (hidden by default)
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
        
        # Adaptive Threshold Toggle
        self.adaptive_var = tk.BooleanVar(value=self.config['adaptive_ear_enabled']) 
        tk.Checkbutton(right, text="🎯 Adaptive Threshold", variable=self.adaptive_var,
                      bg=self.colors['card'], fg=self.colors['text'], selectcolor=self.colors['card']).pack(anchor=tk.W, padx=20)
        
        # Audio Alerts Toggle
        self.audio_var = tk.BooleanVar(value=self.config['enable_audio'])
        tk.Checkbutton(right, text="🔊 Audio Alerts", variable=self.audio_var,
                      bg=self.colors['card'], fg=self.colors['text'], selectcolor=self.colors['card']).pack(anchor=tk.W, padx=20)
        
        # Voice Warnings Toggle
        self.tts_var = tk.BooleanVar(value=self.config['enable_tts'])
        tk.Checkbutton(right, text="🎤 Voice Warnings (TTS)", variable=self.tts_var,
                      bg=self.colors['card'], fg=self.colors['text'], selectcolor=self.colors['card']).pack(anchor=tk.W, padx=20)
        
        ModernButton(right, "💾 Save Settings", self.save_settings,
                     width=350).pack(pady=20, padx=10)
        
        tk.Label(right, text="📝 Alert Log", bg=self.colors['card'],
                 fg=self.colors['text'], font=("Segoe UI", 12, "bold")).pack(pady=10)
        
        self.log_text = tk.Text(right, height=20, bg='#1a1a2e', fg=self.colors['text'],
                               font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=10)
        
        ModernButton(right, "🗑️ Clear Log", self.clear_log,
                     bg_color=self.colors['danger'], width=350).pack(pady=10, padx=10)
        
        self.toggle_debug() # Set initial debug visibility

    
    def toggle_debug(self):
        """Shows or hides the debug information frame."""
        if self.debug_var.get():
            self.debug_frame.pack(pady=10)
        else:
            self.debug_frame.pack_forget()
            
    def update_debug_info(self):
        """Updates the debug labels with current thresholds and baselines."""
        threshold = self.detection_logic.get_threshold()
        self.debug_threshold.config(text=f"Threshold: {threshold:.3f}")
        
        baseline = self.detection_logic.baseline_ear
        self.debug_baseline.config(text=f"Baseline: {baseline:.3f}" if baseline else "Baseline: N/A")
    
    def log(self, msg):
        """Adds a timestamped message to the log text area."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END)
    
    def clear_log(self):
        """Clears the log text area."""
        self.log_text.delete(1.0, tk.END)
    
    def test_camera(self):
        """Tests camera connection."""
        try:
            test_cap = cv2.VideoCapture(self.config['camera_index'], cv2.CAP_DSHOW if sys.platform == 'win32' else 0)
            if test_cap.isOpened():
                ret, _ = test_cap.read()
                test_cap.release()
                messagebox.showinfo("Test", "Camera OK!" if ret else "Camera opened but no frame")
            else:
                messagebox.showerror("Test", "Cannot open camera")
        except Exception as e:
            messagebox.showerror("Test", str(e))
    
    def save_settings(self):
        """Saves current UI settings to the config file."""
        self.config['adaptive_ear_enabled'] = self.adaptive_var.get()
        self.config['enable_audio'] = self.audio_var.get()
        self.config['enable_tts'] = self.tts_var.get()
        self.config['debug_mode'] = self.debug_var.get()
        # Update the objects with the new configuration
        self.detection_logic.config = self.config
        self.alerts.config = self.config
        
        save_config(self.config)
        messagebox.showinfo("Settings", "Configuration saved!")
    
    def toggle_detection(self):
        """Starts or stops the main detection loop."""
        if not self.is_running:
            self.start_detection()
        else:
            self.stop_detection()
    
    def start_detection(self):
        """Initializes video capture and detection resources."""
        mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                                               min_detection_confidence=0.5, min_tracking_confidence=0.5)
        
        self.cap = cv2.VideoCapture(self.config['camera_index'], cv2.CAP_DSHOW if sys.platform == 'win32' else 0)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.detection_logic.reset()
        self.alerts.reset()
        
        # Start calibration if enabled
        if self.adaptive_var.get():
            self.detection_logic.start_calibration()
            self.log(f"Calibration started ({self.config['calibration_frames']} frames)")
        
        self.is_running = True
        self.start_btn.configure_text("⏸ Stop")
        self.status_label.config(text="● Online", fg=self.colors['success'])
        self.log("✅ Detection loop started")
        
        self.detect_loop()
    
    def stop_detection(self):
        """Releases resources and stops the loop."""
        self.is_running = False
        if self.cap:
            self.cap.release()
        if self.face_mesh:
            self.face_mesh.close()
        
        self.start_btn.configure_text("▶ Start")
        self.status_label.config(text="● Offline", fg=self.colors['danger'])
        self.video_label.config(image='')
        self.calibration_label.config(text="")
        self.log("⏹ Detection stopped")
    
    def detect_loop(self):
        """The main loop for processing video frames."""
        if not self.is_running:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            self.stop_detection()
            return
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Use a smaller copy for detection processing for speed, but process on full frame for landmarks
        results = self.face_mesh.process(rgb)
        
        ear = 0.0
        face_detected = False
        
        if results.multi_face_landmarks:
            face_detected = True
            
            # Use the first detected face
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Extract and scale the eye coordinates
            def get_eye_coords(indices):
                coords = []
                for idx in indices:
                    x = int(landmarks[idx].x * frame.shape[1])
                    y = int(landmarks[idx].y * frame.shape[0])
                    coords.append((x, y))
                    # Draw points for debugging
                    if self.debug_var.get():
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
                return coords

            left_eye_coords = get_eye_coords(self.detection_logic.LEFT_EYE)
            right_eye_coords = get_eye_coords(self.detection_logic.RIGHT_EYE)
            
            # Calculate EAR
            left_ear = self.detection_logic.eye_aspect_ratio(left_eye_coords)
            right_ear = self.detection_logic.eye_aspect_ratio(right_eye_coords)
            ear = (left_ear + right_ear) / 2.0
            
            # Calibration logic
            if self.detection_logic.is_calibrating:
                is_done = self.detection_logic.calibrate_frame(ear)
                count = len(self.detection_logic.calibration_ears)
                self.calibration_label.config(text=f"CALIBRATING... {count}/{self.config['calibration_frames']} (Keep eyes open)")
                if is_done:
                    self.log(f"Calibration complete. Baseline EAR: {self.detection_logic.baseline_ear:.3f}")
                    self.log(f"New Adaptive Threshold: {self.detection_logic.adaptive_threshold:.3f}")
                    self.calibration_label.config(text="CALIBRATION COMPLETE!", fg=self.colors['success'])
            
            # Core detection logic
            alert_level = self.detection_logic.process_frame(ear)
            
            # Alert System
            alert_message = self.alerts.trigger_alert(alert_level)
            if alert_message:
                self.log(alert_message)
                
            # Draw status on frame
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Alert Lvl: {alert_level}", (450, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            # Update UI stats
            self.ear_label.config(text=f"EAR: {ear:.3f}")
            self.frames_label.config(text=f"Frames: {self.detection_logic.counter}")
            self.alert_label.config(text=f"Alert: {alert_level}", 
                                    fg=self.colors.get({0:'text', 3:'danger', 4:'danger'}.get(alert_level, 'text')))
            
            if self.debug_var.get():
                self.update_debug_info()
                
            self.no_face_counter = 0

        else:
            self.no_face_counter += 1
            if self.no_face_counter > 30: # If no face for 1 second (approx)
                self.face_label.config(text="Face: Lost", fg=self.colors['warning'])
                self.detection_logic.reset() # Reset state if face is lost
                self.alerts.reset()
                self.calibration_label.config(text="NO FACE DETECTED! Find face for detection/calibration.")

        # Display the frame in Tkinter
        img = Image.fromarray(frame)
        img_tk = ImageTk.PhotoImage(image=img)
        self.video_label.img_tk = img_tk
        self.video_label.config(image=img_tk)
        
        # Schedule the next call
        self.root.after(33, self.detect_loop) # ~30 FPS
    
    def on_closing(self):
        """Handles closing the application cleanly."""
        if self.is_running:
            self.stop_detection()
        self.root.destroy()

if __name__ == "__main__":
    # Note: On some systems, winsound and pyttsx3 can cause issues if not
    # run in the main thread/process. This app uses threads to mitigate 
    # blocking the main loop.
    root = tk.Tk()
    app = App(root)
    root.mainloop()