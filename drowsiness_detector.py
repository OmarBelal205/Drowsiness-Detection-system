import cv2
import mediapipe as mp
from scipy.spatial import distance
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import json
import os
from datetime import datetime
import sys

# Cross-platform audio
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


class ModernButton(tk.Canvas):
    """Custom modern button with hover effects"""
    def __init__(self, parent, text, command, bg_color="#4A90E2", hover_color="#357ABD", 
                 text_color="white", width=200, height=40):
        super().__init__(parent, width=width, height=height, highlightthickness=0, bg=parent['bg'])
        
        self.bg_color = bg_color
        self.hover_color = hover_color
        self.text_color = text_color
        self.command = command
        self.text = text
        
        # Draw button
        self.rect = self.create_rectangle(0, 0, width, height, fill=bg_color, outline="", width=0)
        self.text_id = self.create_text(width/2, height/2, text=text, fill=text_color, 
                                        font=("Segoe UI", 11, "bold"))
        
        # Bind events
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)
        self.bind("<Button-1>", self.on_click)
        
    def on_enter(self, e):
        self.itemconfig(self.rect, fill=self.hover_color)
        
    def on_leave(self, e):
        self.itemconfig(self.rect, fill=self.bg_color)
        
    def on_click(self, e):
        if self.command:
            self.command()
    
    def configure_text(self, text):
        self.itemconfig(self.text_id, text=text)


class DrowsinessDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Drowsiness Detection System")
        self.root.geometry("1100x900")
        self.root.resizable(True, True)
        
        # Modern color scheme
        self.colors = {
            'bg': '#1E1E2E',
            'card': '#2A2A3E',
            'accent': '#4A90E2',
            'success': '#50C878',
            'danger': '#E74C3C',
            'warning': '#F39C12',
            'text': '#E0E0E0',
            'text_dim': '#A0A0A0',
            'border': '#3A3A4E'
        }
        
        self.root.configure(bg=self.colors['bg'])
        
        # Variables
        self.is_running = False
        self.cap = None
        self.face_mesh = None
        self.config = self.load_config()
        self.alert_log = []
        
        # Detection variables
        self.counter = 0
        self.alarm_on = False
        self.no_face_counter = 0
        self.last_no_face_warning = 0
        self.red_flash_frame = 0
        
        # Eye landmarks for MediaPipe
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        
        # Create UI
        self.create_modern_ui()
        
        # Bind close event
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def load_config(self):
        """Load configuration from file"""
        default_config = {
            'eye_ar_thresh': 0.25,
            'consec_frames': 20,
            'enable_audio': True,
            'enable_tts': True,
            'camera_index': 0
        }
        
        if os.path.exists('drowsiness_config.json'):
            try:
                with open('drowsiness_config.json', 'r') as f:
                    return json.load(f)
            except:
                return default_config
        return default_config
    
    def save_config(self):
        """Save configuration to file"""
        with open('drowsiness_config.json', 'w') as f:
            json.dump(self.config, f, indent=4)
    
    def create_card(self, parent, title):
        """Create a modern card widget"""
        card = tk.Frame(parent, bg=self.colors['card'], relief=tk.FLAT)
        
        # Title
        title_label = tk.Label(card, text=title, bg=self.colors['card'], 
                              fg=self.colors['text'], font=("Segoe UI", 12, "bold"))
        title_label.pack(anchor=tk.W, padx=20, pady=(15, 10))
        
        # Separator
        separator = tk.Frame(card, bg=self.colors['border'], height=1)
        separator.pack(fill=tk.X, padx=20, pady=(0, 15))
        
        # Content frame
        content = tk.Frame(card, bg=self.colors['card'])
        content.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 15))
        
        return card, content
    
    def create_modern_ui(self):
        """Create the modern user interface"""
        # Configure root
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        
        # Main scrollable container
        canvas = tk.Canvas(self.root, bg=self.colors['bg'], highlightthickness=0)
        scrollbar = tk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['bg'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        
        # Mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Header
        header = tk.Frame(scrollable_frame, bg=self.colors['bg'])
        header.pack(fill=tk.X, padx=20, pady=(20, 10))
        
        title_label = tk.Label(header, text="👁️ Drowsiness Detection System", 
                              bg=self.colors['bg'], fg=self.colors['text'],
                              font=("Segoe UI", 24, "bold"))
        title_label.pack(side=tk.LEFT)
        
        # Status indicator
        self.status_dot = tk.Canvas(header, width=20, height=20, bg=self.colors['bg'], 
                                    highlightthickness=0)
        self.status_dot.pack(side=tk.RIGHT, padx=(0, 10))
        self.status_circle = self.status_dot.create_oval(2, 2, 18, 18, 
                                                         fill=self.colors['danger'], outline="")
        
        self.status_label = tk.Label(header, text="Offline", bg=self.colors['bg'], 
                                    fg=self.colors['danger'], font=("Segoe UI", 11, "bold"))
        self.status_label.pack(side=tk.RIGHT)
        
        # Main content area
        content_frame = tk.Frame(scrollable_frame, bg=self.colors['bg'])
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Left column
        left_column = tk.Frame(content_frame, bg=self.colors['bg'])
        left_column.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Video card
        video_card, video_content = self.create_card(left_column, "📹 Live Camera Feed")
        video_card.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        # Video display with rounded appearance
        video_frame = tk.Frame(video_content, bg='#000000', relief=tk.FLAT)
        video_frame.pack()
        
        self.video_canvas = tk.Canvas(video_frame, width=640, height=480, 
                                      bg='#000000', highlightthickness=0)
        self.video_canvas.pack(padx=2, pady=2)
        
        self.video_label = tk.Label(self.video_canvas, bg='#000000')
        self.video_label.place(x=0, y=0)
        
        # Control buttons
        button_frame = tk.Frame(video_content, bg=self.colors['card'])
        button_frame.pack(pady=(15, 0))
        
        self.start_button = ModernButton(button_frame, "▶ Start Detection", 
                                        self.toggle_detection, 
                                        bg_color=self.colors['success'],
                                        hover_color="#45B369")
        self.start_button.pack(side=tk.LEFT, padx=5)
        
        test_button = ModernButton(button_frame, "🔍 Test Camera", 
                                   self.test_camera,
                                   bg_color=self.colors['accent'],
                                   hover_color="#357ABD",
                                   width=150)
        test_button.pack(side=tk.LEFT, padx=5)
        
        # Stats card
        stats_card, stats_content = self.create_card(left_column, "📊 Real-time Statistics")
        stats_card.pack(fill=tk.X)
        
        # Stats grid
        stats_grid = tk.Frame(stats_content, bg=self.colors['card'])
        stats_grid.pack(fill=tk.X)
        
        self.create_stat_box(stats_grid, "Eye Aspect Ratio", "0.00", 0, 0)
        self.create_stat_box(stats_grid, "Closed Frames", "0", 0, 1)
        self.create_stat_box(stats_grid, "Total Alerts", "0", 1, 0)
        self.create_stat_box(stats_grid, "Face Status", "Not Detected", 1, 1)
        
        # Right column
        right_column = tk.Frame(content_frame, bg=self.colors['bg'])
        right_column.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        
        # Settings card
        settings_card, settings_content = self.create_card(right_column, "⚙️ Settings")
        settings_card.pack(fill=tk.BOTH, pady=(0, 15))
        
        # Settings with modern sliders and toggles
        self.create_setting_row(settings_content, "EAR Threshold", 0.1, 0.4, 0.01, 'eye_ar_thresh')
        self.create_setting_row(settings_content, "Alert Frames", 10, 60, 5, 'consec_frames')
        self.create_setting_row(settings_content, "Camera Index", 0, 5, 1, 'camera_index')
        
        # Checkboxes
        checkbox_frame = tk.Frame(settings_content, bg=self.colors['card'])
        checkbox_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.audio_var = tk.BooleanVar(value=self.config['enable_audio'])
        audio_check = tk.Checkbutton(checkbox_frame, text="🔊 Audio Alerts", 
                                    variable=self.audio_var, bg=self.colors['card'],
                                    fg=self.colors['text'], selectcolor=self.colors['accent'],
                                    font=("Segoe UI", 10), activebackground=self.colors['card'])
        audio_check.pack(anchor=tk.W, pady=5)
        
        self.tts_var = tk.BooleanVar(value=self.config['enable_tts'])
        tts_check = tk.Checkbutton(checkbox_frame, text="🎤 Voice Warnings", 
                                   variable=self.tts_var, bg=self.colors['card'],
                                   fg=self.colors['text'], selectcolor=self.colors['accent'],
                                   font=("Segoe UI", 10), activebackground=self.colors['card'])
        tts_check.pack(anchor=tk.W, pady=5)
        
        # Save button
        save_btn = ModernButton(settings_content, "💾 Save Settings", 
                               self.save_settings, width=250,
                               bg_color=self.colors['accent'])
        save_btn.pack(pady=(15, 0))
        
        # Log card
        log_card, log_content = self.create_card(right_column, "📝 Alert Log")
        log_card.pack(fill=tk.BOTH, expand=True)
        
        # Log text with scrollbar
        log_frame = tk.Frame(log_content, bg=self.colors['card'])
        log_frame.pack(fill=tk.BOTH, expand=True)
        
        log_scroll = tk.Scrollbar(log_frame, orient=tk.VERTICAL)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.log_text = tk.Text(log_frame, height=15, width=40, 
                               yscrollcommand=log_scroll.set, wrap=tk.WORD,
                               bg='#1a1a2e', fg=self.colors['text'],
                               font=("Consolas", 9), relief=tk.FLAT,
                               insertbackground=self.colors['text'])
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.config(command=self.log_text.yview)
        
        # Clear log button
        clear_btn = ModernButton(log_content, "🗑️ Clear Log", 
                                self.clear_log, width=250,
                                bg_color=self.colors['danger'],
                                hover_color="#C0392B")
        clear_btn.pack(pady=(10, 0))
    
    def create_stat_box(self, parent, label, value, row, col):
        """Create a stat display box"""
        box = tk.Frame(parent, bg='#1a1a2e', relief=tk.FLAT)
        box.grid(row=row, column=col, padx=10, pady=10, sticky="nsew")
        parent.grid_columnconfigure(col, weight=1)
        
        label_widget = tk.Label(box, text=label, bg='#1a1a2e', 
                               fg=self.colors['text_dim'], 
                               font=("Segoe UI", 9))
        label_widget.pack(pady=(10, 5))
        
        value_widget = tk.Label(box, text=value, bg='#1a1a2e', 
                               fg=self.colors['text'], 
                               font=("Segoe UI", 16, "bold"))
        value_widget.pack(pady=(0, 10))
        
        # Store references
        if "Eye" in label:
            self.ear_value = value_widget
        elif "Frames" in label:
            self.frames_value = value_widget
        elif "Alerts" in label:
            self.alerts_value = value_widget
        elif "Status" in label:
            self.face_value = value_widget
    
    def create_setting_row(self, parent, label, from_, to, increment, config_key):
        """Create a setting row with slider"""
        frame = tk.Frame(parent, bg=self.colors['card'])
        frame.pack(fill=tk.X, pady=10)
        
        label_widget = tk.Label(frame, text=label, bg=self.colors['card'],
                               fg=self.colors['text'], font=("Segoe UI", 10))
        label_widget.pack(side=tk.LEFT)
        
        var = tk.DoubleVar(value=self.config[config_key]) if isinstance(from_, float) else tk.IntVar(value=self.config[config_key])
        
        value_label = tk.Label(frame, text=str(self.config[config_key]), 
                              bg=self.colors['card'], fg=self.colors['accent'],
                              font=("Segoe UI", 10, "bold"), width=6)
        value_label.pack(side=tk.RIGHT)
        
        slider = tk.Scale(frame, from_=from_, to=to, resolution=increment,
                         orient=tk.HORIZONTAL, variable=var, bg=self.colors['card'],
                         fg=self.colors['text'], troughcolor='#1a1a2e',
                         highlightthickness=0, showvalue=False,
                         activebackground=self.colors['accent'],
                         command=lambda v: value_label.config(text=f"{float(v):.2f}" if isinstance(from_, float) else str(int(float(v)))))
        slider.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(10, 10))
        
        # Store variable reference
        if 'thresh' in config_key:
            self.ear_thresh_var = var
        elif 'frames' in config_key:
            self.frames_var = var
        elif 'camera' in config_key:
            self.camera_var = var
    
    def test_camera(self):
        """Test if camera is working"""
        camera_index = self.camera_var.get()
        try:
            if sys.platform == 'win32':
                test_cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            else:
                test_cap = cv2.VideoCapture(camera_index)
            
            if test_cap.isOpened():
                ret, frame = test_cap.read()
                test_cap.release()
                if ret:
                    messagebox.showinfo("✅ Camera Test", f"Camera {camera_index} is working!")
                else:
                    messagebox.showerror("❌ Camera Test", f"Camera {camera_index} opened but couldn't read frame")
            else:
                messagebox.showerror("❌ Camera Test", f"Could not open camera {camera_index}")
        except Exception as e:
            messagebox.showerror("❌ Camera Test", f"Error: {str(e)}")
    
    def save_settings(self):
        """Save current settings"""
        self.config['eye_ar_thresh'] = self.ear_thresh_var.get()
        self.config['consec_frames'] = self.frames_var.get()
        self.config['enable_audio'] = self.audio_var.get()
        self.config['enable_tts'] = self.tts_var.get()
        self.config['camera_index'] = self.camera_var.get()
        self.save_config()
        messagebox.showinfo("💾 Settings", "Settings saved successfully!")
    
    def log_alert(self, message):
        """Add alert to log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}\n"
        self.log_text.insert(tk.END, log_entry)
        self.log_text.see(tk.END)
        self.alert_log.append(log_entry)
    
    def clear_log(self):
        """Clear the alert log"""
        self.log_text.delete(1.0, tk.END)
        self.alert_log.clear()
    
    def eye_aspect_ratio(self, eye_points):
        """Calculate Eye Aspect Ratio"""
        A = distance.euclidean(eye_points[1], eye_points[5])
        B = distance.euclidean(eye_points[2], eye_points[4])
        C = distance.euclidean(eye_points[0], eye_points[3])
        ear = (A + B) / (2.0 * C)
        return ear
    
    def speak_async(self, text):
        """Speak in a separate thread"""
        if not has_tts or not self.tts_var.get():
            return
        
        def _speak():
            try:
                engine = pyttsx3.init()
                engine.setProperty('rate', 150)
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"Text-to-speech error: {e}")
        
        thread = threading.Thread(target=_speak)
        thread.daemon = True
        thread.start()
    
    def play_beep(self):
        """Play alert beep"""
        if not self.audio_var.get():
            return
        
        if has_winsound:
            try:
                winsound.Beep(1000, 200)
            except Exception as e:
                print(f"Beep error: {e}")
        else:
            print('\a')
    
    def toggle_detection(self):
        """Start or stop detection"""
        if not self.is_running:
            self.start_detection()
        else:
            self.stop_detection()
    
    def start_detection(self):
        """Start drowsiness detection"""
        mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        camera_index = self.camera_var.get()
        if sys.platform == 'win32':
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"Could not open camera {camera_index}")
            return
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.counter = 0
        self.alarm_on = False
        self.no_face_counter = 0
        self.last_no_face_warning = 0
        self.red_flash_frame = 0
        
        self.is_running = True
        self.start_button.configure_text("⏸ Stop Detection")
        self.start_button.bg_color = self.colors['danger']
        self.start_button.hover_color = "#C0392B"
        self.start_button.itemconfig(self.start_button.rect, fill=self.colors['danger'])
        
        self.status_label.config(text="Online", fg=self.colors['success'])
        self.status_dot.itemconfig(self.status_circle, fill=self.colors['success'])
        
        self.log_alert("✅ Detection started")
        self.detect_loop()
    
    def stop_detection(self):
        """Stop drowsiness detection"""
        self.is_running = False
        
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None
        
        self.start_button.configure_text("▶ Start Detection")
        self.start_button.bg_color = self.colors['success']
        self.start_button.hover_color = "#45B369"
        self.start_button.itemconfig(self.start_button.rect, fill=self.colors['success'])
        
        self.status_label.config(text="Offline", fg=self.colors['danger'])
        self.status_dot.itemconfig(self.status_circle, fill=self.colors['danger'])
        
        self.video_label.config(image='')
        self.log_alert("⏹ Detection stopped")
    
    def detect_loop(self):
        """Main detection loop"""
        if not self.is_running:
            return
        
        ret, frame = self.cap.read()
        
        if not ret:
            self.stop_detection()
            messagebox.showerror("Error", "Failed to read from camera")
            return
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        ear_threshold = self.ear_thresh_var.get()
        consec_frames = self.frames_var.get()
        
        if results.multi_face_landmarks:
            self.face_value.config(text="Detected", fg=self.colors['success'])
            self.no_face_counter = 0
            self.last_no_face_warning = 0
            self.red_flash_frame = 0
            
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape
                
                left_eye_points = []
                right_eye_points = []
                
                for idx in self.LEFT_EYE:
                    x = int(face_landmarks.landmark[idx].x * w)
                    y = int(face_landmarks.landmark[idx].y * h)
                    left_eye_points.append((x, y))
                
                for idx in self.RIGHT_EYE:
                    x = int(face_landmarks.landmark[idx].x * w)
                    y = int(face_landmarks.landmark[idx].y * h)
                    right_eye_points.append((x, y))
                
                left_ear = self.eye_aspect_ratio(left_eye_points)
                right_ear = self.eye_aspect_ratio(right_eye_points)
                ear = (left_ear + right_ear) / 2.0
                
                for point in left_eye_points:
                    cv2.circle(frame, point, 3, (0, 255, 0), -1)
                for point in right_eye_points:
                    cv2.circle(frame, point, 3, (0, 255, 0), -1)
                
                self.ear_value.config(text=f"{ear:.3f}")
                
                if ear < ear_threshold:
                    self.counter += 1
                    self.frames_value.config(text=str(self.counter))
                    
                    if self.counter >= consec_frames:
                        if not self.alarm_on:
                            self.alarm_on = True
                            self.log_alert("⚠️ DROWSINESS DETECTED!")
                            
                            current = int(self.alerts_value.cget("text"))
                            self.alerts_value.config(text=str(current + 1))
                        
                        cv2.putText(frame, "DROWSINESS ALERT!", (10, 40),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                        
                        self.play_beep()
                else:
                    self.counter = 0
                    self.alarm_on = False
                    self.frames_value.config(text=str(self.counter))
                
                cv2.putText(frame, f"EAR: {ear:.2f}", (10, 470),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        else:
            self.face_value.config(text="Not Detected", fg=self.colors['danger'])
            self.no_face_counter += 1
            self.red_flash_frame += 1
            
            overlay = frame.copy()
            alpha = 0.6 if (self.red_flash_frame // 15) % 2 == 0 else 0.3
            overlay[:] = (0, 0, 255)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            
            cv2.putText(frame, "NO FACE DETECTED", (120, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            
            if self.no_face_counter >= 30:
                if self.no_face_counter == 30 or (self.no_face_counter - self.last_no_face_warning) >= 60:
                    self.speak_async("No face detected")
                    self.last_no_face_warning = self.no_face_counter
                    self.log_alert("👤 No face detected warning")
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(frame_rgb, (640, 480))
        
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        
        self.root.after(10, self.detect_loop)
    
    def on_closing(self):
        """Handle window close event"""
        self.stop_detection()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessDetectorApp(root)
    root.mainloop()