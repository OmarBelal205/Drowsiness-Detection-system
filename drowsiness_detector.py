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


class DrowsinessDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Drowsiness Detection System")
        self.root.geometry("1050x850")  # Made bigger
        # Allow resizing
        self.root.resizable(True, True)
        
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
        self.create_ui()
        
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
    
    def create_ui(self):
        """Create the user interface"""
        # Configure root grid weights
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        
        # Create canvas with scrollbar for entire window
        canvas = tk.Canvas(self.root)
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Pack canvas and scrollbar
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        
        # Enable mouse wheel scrolling
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        
        # Main container (now inside scrollable frame)
        main_frame = ttk.Frame(scrollable_frame, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        main_frame.grid_rowconfigure(0, weight=0)
        main_frame.grid_rowconfigure(1, weight=0)
        main_frame.grid_rowconfigure(2, weight=1)
        main_frame.grid_columnconfigure(0, weight=1)
        main_frame.grid_columnconfigure(1, weight=1)
        
        # Video frame
        video_frame = ttk.LabelFrame(main_frame, text="Camera Feed", padding="5")
        video_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Fixed size canvas for video
        self.video_canvas = tk.Canvas(video_frame, width=640, height=480, bg='black', highlightthickness=0)
        self.video_canvas.pack()
        
        self.video_label = tk.Label(self.video_canvas, bg='black')
        self.video_label.place(x=0, y=0)
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        
        # Start/Stop button
        self.start_button = ttk.Button(control_frame, text="Start Detection", 
                                       command=self.toggle_detection, width=20)
        self.start_button.grid(row=0, column=0, pady=5)
        
        # Status label
        self.status_label = tk.Label(control_frame, text="Status: Stopped", 
                                     font=('Arial', 10, 'bold'), fg='red')
        self.status_label.grid(row=1, column=0, pady=5)
        
        # Statistics
        stats_frame = ttk.LabelFrame(control_frame, text="Statistics", padding="10")
        stats_frame.grid(row=2, column=0, pady=10, sticky=(tk.W, tk.E))
        
        self.ear_label = tk.Label(stats_frame, text="EAR: 0.00", font=('Arial', 9))
        self.ear_label.grid(row=0, column=0, sticky=tk.W, pady=2)
        
        self.frames_label = tk.Label(stats_frame, text="Closed Frames: 0", font=('Arial', 9))
        self.frames_label.grid(row=1, column=0, sticky=tk.W, pady=2)
        
        self.alerts_label = tk.Label(stats_frame, text="Total Alerts: 0", font=('Arial', 9))
        self.alerts_label.grid(row=2, column=0, sticky=tk.W, pady=2)
        
        self.face_status_label = tk.Label(stats_frame, text="Face: Not Detected", 
                                          font=('Arial', 9), fg='red')
        self.face_status_label.grid(row=3, column=0, sticky=tk.W, pady=2)
        
        # Settings panel
        settings_frame = ttk.LabelFrame(main_frame, text="Settings", padding="10")
        settings_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # EAR Threshold
        ttk.Label(settings_frame, text="EAR Threshold:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.ear_thresh_var = tk.DoubleVar(value=self.config['eye_ar_thresh'])
        ear_spinbox = ttk.Spinbox(settings_frame, from_=0.1, to=0.4, increment=0.01,
                                  textvariable=self.ear_thresh_var, width=10)
        ear_spinbox.grid(row=0, column=1, sticky=tk.W, pady=5)
        
        # Consecutive Frames
        ttk.Label(settings_frame, text="Alert After Frames:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.frames_var = tk.IntVar(value=self.config['consec_frames'])
        frames_spinbox = ttk.Spinbox(settings_frame, from_=10, to=60, increment=5,
                                     textvariable=self.frames_var, width=10)
        frames_spinbox.grid(row=1, column=1, sticky=tk.W, pady=5)
        
        # Audio alert checkbox
        self.audio_var = tk.BooleanVar(value=self.config['enable_audio'])
        audio_check = ttk.Checkbutton(settings_frame, text="Enable Audio Alerts",
                                     variable=self.audio_var)
        audio_check.grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=5)
        
        # TTS checkbox
        self.tts_var = tk.BooleanVar(value=self.config['enable_tts'])
        tts_check = ttk.Checkbutton(settings_frame, text="Enable Voice Warnings",
                                   variable=self.tts_var)
        tts_check.grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=5)
        
        # Camera index
        ttk.Label(settings_frame, text="Camera Index:").grid(row=4, column=0, sticky=tk.W, pady=5)
        self.camera_var = tk.IntVar(value=self.config['camera_index'])
        camera_spinbox = ttk.Spinbox(settings_frame, from_=0, to=5, increment=1,
                                    textvariable=self.camera_var, width=10)
        camera_spinbox.grid(row=4, column=1, sticky=tk.W, pady=5)
        
        # Save settings button
        save_button = ttk.Button(settings_frame, text="Save Settings", 
                                command=self.save_settings)
        save_button.grid(row=5, column=0, columnspan=2, pady=10)
        
        # Test camera button
        test_button = ttk.Button(settings_frame, text="Test Camera", 
                                command=self.test_camera)
        test_button.grid(row=6, column=0, columnspan=2, pady=5)
        
        # Log panel
        log_frame = ttk.LabelFrame(main_frame, text="Alert Log", padding="10")
        log_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # Create frame for text and scrollbar
        log_container = ttk.Frame(log_frame)
        log_container.pack(fill=tk.BOTH, expand=True)
        
        # Log text widget with scrollbar
        log_scroll = ttk.Scrollbar(log_container, orient=tk.VERTICAL)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.log_text = tk.Text(log_container, height=8, width=100, 
                                yscrollcommand=log_scroll.set, wrap=tk.WORD)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_scroll.config(command=self.log_text.yview)
        
        # Clear log button
        clear_button = ttk.Button(log_frame, text="Clear Log", command=self.clear_log)
        clear_button.pack(pady=(5, 0))
    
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
                    messagebox.showinfo("Camera Test", f"Camera {camera_index} is working!")
                else:
                    messagebox.showerror("Camera Test", f"Camera {camera_index} opened but couldn't read frame")
            else:
                messagebox.showerror("Camera Test", f"Could not open camera {camera_index}")
        except Exception as e:
            messagebox.showerror("Camera Test", f"Error: {str(e)}")
    
    def save_settings(self):
        """Save current settings"""
        self.config['eye_ar_thresh'] = self.ear_thresh_var.get()
        self.config['consec_frames'] = self.frames_var.get()
        self.config['enable_audio'] = self.audio_var.get()
        self.config['enable_tts'] = self.tts_var.get()
        self.config['camera_index'] = self.camera_var.get()
        self.save_config()
        messagebox.showinfo("Settings", "Settings saved successfully!")
    
    def log_alert(self, message):
        """Add alert to log"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
            print('\a')  # System beep fallback
    
    def toggle_detection(self):
        """Start or stop detection"""
        if not self.is_running:
            self.start_detection()
        else:
            self.stop_detection()
    
    def start_detection(self):
        """Start drowsiness detection"""
        # Initialize MediaPipe
        mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Open webcam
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
        
        # Reset counters
        self.counter = 0
        self.alarm_on = False
        self.no_face_counter = 0
        self.last_no_face_warning = 0
        self.red_flash_frame = 0
        
        # Update UI
        self.is_running = True
        self.start_button.config(text="Stop Detection")
        self.status_label.config(text="Status: Running", fg='green')
        self.log_alert("Detection started")
        
        # Start detection loop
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
        
        # Update UI
        self.start_button.config(text="Start Detection")
        self.status_label.config(text="Status: Stopped", fg='red')
        self.video_label.config(image='')
        self.log_alert("Detection stopped")
    
    def detect_loop(self):
        """Main detection loop"""
        if not self.is_running:
            return
        
        ret, frame = self.cap.read()
        
        if not ret:
            self.stop_detection()
            messagebox.showerror("Error", "Failed to read from camera")
            return
        
        # Flip for mirror view
        frame = cv2.flip(frame, 1)
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = self.face_mesh.process(rgb_frame)
        
        # Get current settings
        ear_threshold = self.ear_thresh_var.get()
        consec_frames = self.frames_var.get()
        
        if results.multi_face_landmarks:
            # Face detected
            self.face_status_label.config(text="Face: Detected", fg='green')
            self.no_face_counter = 0
            self.last_no_face_warning = 0
            self.red_flash_frame = 0
            
            for face_landmarks in results.multi_face_landmarks:
                h, w, _ = frame.shape
                
                # Extract eye points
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
                
                # Calculate EAR
                left_ear = self.eye_aspect_ratio(left_eye_points)
                right_ear = self.eye_aspect_ratio(right_eye_points)
                ear = (left_ear + right_ear) / 2.0
                
                # Draw eye points
                for point in left_eye_points:
                    cv2.circle(frame, point, 2, (0, 255, 0), -1)
                for point in right_eye_points:
                    cv2.circle(frame, point, 2, (0, 255, 0), -1)
                
                # Update EAR label
                self.ear_label.config(text=f"EAR: {ear:.2f}")
                
                # Check for drowsiness
                if ear < ear_threshold:
                    self.counter += 1
                    self.frames_label.config(text=f"Closed Frames: {self.counter}")
                    
                    if self.counter >= consec_frames:
                        if not self.alarm_on:
                            self.alarm_on = True
                            self.log_alert("DROWSINESS DETECTED!")
                            
                            # Update alerts count
                            current = self.alerts_label.cget("text")
                            count = int(current.split(": ")[1]) + 1
                            self.alerts_label.config(text=f"Total Alerts: {count}")
                        
                        # Display warning
                        cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        
                        # Play beep
                        self.play_beep()
                else:
                    self.counter = 0
                    self.alarm_on = False
                    self.frames_label.config(text=f"Closed Frames: {self.counter}")
                
                # Display EAR on frame
                cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        else:
            # No face detected
            self.face_status_label.config(text="Face: Not Detected", fg='red')
            self.no_face_counter += 1
            self.red_flash_frame += 1
            
            # Create red flashing overlay
            overlay = frame.copy()
            alpha = 0.6 if (self.red_flash_frame // 15) % 2 == 0 else 0.3
            overlay[:] = (0, 0, 255)
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            
            # Display warning
            cv2.putText(frame, "NO FACE DETECTED", (100, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            
            # Voice warning
            if self.no_face_counter >= 30:
                if self.no_face_counter == 30 or (self.no_face_counter - self.last_no_face_warning) >= 60:
                    self.speak_async("No face detected")
                    self.last_no_face_warning = self.no_face_counter
                    self.log_alert("No face detected warning")
        
        # Convert frame to PhotoImage for Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Resize to fit canvas if needed
        frame_rgb = cv2.resize(frame_rgb, (640, 480))
        
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)
        
        # Schedule next frame
        self.root.after(10, self.detect_loop)
    
    def on_closing(self):
        """Handle window close event"""
        self.stop_detection()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = DrowsinessDetectorApp(root)
    root.mainloop()