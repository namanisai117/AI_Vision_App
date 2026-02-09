import os
import cv2
import time
import threading
import geocoder
import pytesseract
import pandas as pd
import customtkinter as ctk
import mediapipe as mp
import pyaudio
import wave
import speech_recognition as sr
from PIL import Image
from ultralytics import YOLO
from deepface import DeepFace
from datetime import datetime

# --- CONFIGURATION ---
ctk.set_appearance_mode("dark")
# Update this path if Tesseract is installed elsewhere
TESS_PATH = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
pytesseract.pytesseract.tesseract_cmd = TESS_PATH

class TitanOmegaApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Titan Omega Intelligence Terminal v7.0")
        self.geometry("1600x950")

        # --- DATA STORAGE ---
        self.face_info = "Gender: -- | Age: --"
        self.geo_info = "Locating GPS..."
        self.behavior_status = "Normal"
        self.voice_text = "Listening..."
        self.log_data = []
        
        # --- RECORDING STATES ---
        self.is_recording = False
        self.video_writer = None
        self.audio_frames = []
        self.audio_stream = None
        self.p_audio = pyaudio.PyAudio()

        # --- AI ENGINES ---
        self.yolo = YOLO('yolov8n.pt') 
        self.cap = cv2.VideoCapture(0)
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(min_detection_confidence=0.7)
        self.mp_draw = mp.solutions.drawing_utils

        # --- UI LAYOUT ---
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        
        self.sidebar = ctk.CTkFrame(self, width=420, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        
        ctk.CTkLabel(self.sidebar, text="TITAN OMEGA", font=("Orbitron", 26, "bold"), text_color="#1f6aa5").pack(pady=20)
        
        # Dashboard Panels
        self.lbl_geo = self.create_panel("GEOGRAPHIC INTEL", "Waiting...")
        self.lbl_bio = self.create_panel("BIOMETRIC SCAN", "Waiting...")
        self.lbl_pose = self.create_panel("BEHAVIOR / BODY", "Normal")
        self.lbl_voice = self.create_panel("VOICE COMMANDS", "Ready")
        self.lbl_obj = self.create_panel("OBJECTS DETECTED", "None")
        self.lbl_ocr = self.create_panel("OCR / TEXT DATA", "---")

        # Control Center
        self.rec_btn = ctk.CTkButton(self.sidebar, text="🔴 START RECORDING", fg_color="#990000", 
                                     hover_color="#660000", command=self.toggle_recording, font=("Arial", 14, "bold"))
        self.rec_btn.pack(pady=15, padx=20, fill="x")

        self.btn_save = ctk.CTkButton(self.sidebar, text="📊 EXPORT MASTER EXCEL", 
                                     command=self.save_master_log, fg_color="#2b8a3e")
        self.btn_save.pack(pady=5, padx=20, fill="x")

        # Main Camera Stream
        self.video_label = ctk.CTkLabel(self, text="")
        self.video_label.grid(row=0, column=1, padx=20, pady=20)

        # --- START INTELLIGENCE THREADS ---
        threading.Thread(target=self.geo_engine, daemon=True).start()
        threading.Thread(target=self.voice_engine, daemon=True).start()
        threading.Thread(target=self.face_engine, daemon=True).start()
        self.update_main_loop()

    def create_panel(self, title, text):
        f = ctk.CTkFrame(self.sidebar, fg_color="#0d0d0d", corner_radius=8)
        f.pack(fill="x", padx=15, pady=5)
        ctk.CTkLabel(f, text=title, font=("Arial", 10, "bold"), text_color="#3b8ed0").pack(anchor="w", padx=10, pady=2)
        lbl = ctk.CTkLabel(f, text=text, font=("Arial", 12), wraplength=380, justify="left")
        lbl.pack(anchor="w", padx=10, pady=5)
        return lbl

    def toggle_recording(self):
        if not self.is_recording:
            # START RECORDING SESSION
            self.is_recording = True
            self.rec_btn.configure(text="⬛ STOP RECORDING", fg_color="#555555")
            
            # Video Setup
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            w = int(self.cap.get(3))
            h = int(self.cap.get(4))
            self.video_writer = cv2.VideoWriter(f"Titan_Video_{ts}.avi", fourcc, 20.0, (w, h))
            
            # Audio Setup
            self.audio_frames = []
            self.audio_stream = self.p_audio.open(format=pyaudio.paInt16, channels=1, rate=44100, 
                                                 input=True, frames_per_buffer=1024)
            threading.Thread(target=self.audio_capture_loop, daemon=True).start()
        else:
            # STOP RECORDING SESSION
            self.is_recording = False
            self.rec_btn.configure(text="🔴 START RECORDING", fg_color="#990000")
            
            if self.video_writer:
                self.video_writer.release()
            
            if self.audio_stream:
                self.audio_stream.stop_stream()
                self.audio_stream.close()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                wf = wave.open(f"Titan_Audio_{ts}.wav", 'wb')
                wf.setnchannels(1)
                wf.setsampwidth(self.p_audio.get_sample_size(pyaudio.paInt16))
                wf.setframerate(44100)
                wf.writeframes(b''.join(self.audio_frames))
                wf.close()

    def audio_capture_loop(self):
        while self.is_recording:
            try:
                data = self.audio_stream.read(1024)
                self.audio_frames.append(data)
            except: break

    def geo_engine(self):
        while True:
            try:
                g = geocoder.ip('me')
                self.geo_info = f"Loc: {g.city}, {g.country}\nLat/Long: {g.latlng}\nTime: {datetime.now().strftime('%H:%M:%S')}"
            except: pass
            time.sleep(60)

    def voice_engine(self):
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            while True:
                try:
                    audio = recognizer.listen(source, phrase_time_limit=3)
                    cmd = recognizer.recognize_google(audio).lower()
                    self.voice_text = f"Heard: '{cmd}'"
                    if "save" in cmd: self.save_master_log()
                except: pass

    def face_engine(self):
        while True:
            ret, frame = self.cap.read()
            if ret:
                try:
                    res = DeepFace.analyze(frame, actions=['age', 'gender'], enforce_detection=False, silent=True)
                    self.face_info = f"Gender: {res[0]['dominant_gender']} | Age: ~{res[0]['age']}"
                except: pass
            time.sleep(3)

    def update_main_loop(self):
        ret, frame = self.cap.read()
        if ret:
            # 1. Full Body Skeleton Tracking
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_res = self.pose.process(rgb_frame)
            if pose_res.pose_landmarks:
                self.mp_draw.draw_landmarks(frame, pose_res.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
                # Fall Detection Check
                if pose_res.pose_landmarks.landmark[0].y > pose_res.pose_landmarks.landmark[24].y:
                    self.behavior_status = "⚠️ FALL DETECTED"
                else: self.behavior_status = "Status: Active"

            # 2. YOLO Object Detection (All things)
            yolo_res = self.yolo(frame, stream=True, verbose=False)
            objs_found = []
            for r in yolo_res:
                for box in r.boxes:
                    name = self.yolo.names[int(box.cls[0])]
                    objs_found.append(name)
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, name, (x1, y1-10), 1, 1, (0, 255, 0), 2)

            # 3. Tesseract OCR Detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            ocr_text = pytesseract.image_to_string(gray, config='--psm 3').strip()

            # Update Sidebar Panels
            self.lbl_geo.configure(text=self.geo_info)
            self.lbl_bio.configure(text=self.face_info)
            self.lbl_pose.configure(text=self.behavior_status)
            self.lbl_voice.configure(text=self.voice_text)
            self.lbl_obj.configure(text=", ".join(set(objs_found)) if objs_found else "None")
            self.lbl_ocr.configure(text=ocr_text if ocr_text else "---")

            # 4. Global Logging
            self.log_data.append({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Location": self.geo_info.replace("\n", " "),
                "Biometrics": self.face_info,
                "Behavior": self.behavior_status,
                "Objects": ", ".join(set(objs_found)),
                "OCR_Text": ocr_text
            })

            # 5. Handle Recording Save
            if self.is_recording and self.video_writer:
                self.video_writer.write(frame)

            # Render UI
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.video_label.configure(image=ctk.CTkImage(img, size=(1000, 680)))

        self.after(10, self.update_main_loop)

    def save_master_log(self):
        if self.log_data:
            df = pd.DataFrame(self.log_data)
            fname = f"Master_Titan_Log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            df.to_excel(fname, index=False)
            print(f"Log Saved: {fname}")

if __name__ == "__main__":
    app = TitanOmegaApp()
    app.mainloop()