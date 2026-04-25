

import cv2
import face_recognition
import numpy as np
import os
import math
import json
import shutil
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
from datetime import datetime, time
import pandas as pd

CONFIG = {
    'ONTIME_START': time(8, 0),
    'ONTIME_END': time(12, 30),
    'FACE_MODEL': 'hog',
    'TOLERANCE': 0.5,
    'FRAME_SCALE': 0.4,
    'MIN_CONFIDENCE': 85.0,
    'COOLDOWN_SECONDS': 5
}

FILES = {
    'BLOCKED': 'blocked_users.json',
    'ATTENDANCE': 'attendance_data.json',
    'FACES_DIR': 'faces'
}

def calculate_confidence(distance, threshold=CONFIG['TOLERANCE']):
    if distance > threshold:
        return round((1.0 - distance) / ((1.0 - threshold) * 2.0) * 100, 2)
    
    linear = (1.0 - distance) / ((1.0 - threshold) * 2.0)
    return round((linear + ((1.0 - linear) * pow((linear - 0.5) * 2, 0.2))) * 100, 2)

def load_json(filepath, default=None):
    if not os.path.exists(filepath):
        return default or {}
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return default or {}

def save_json(filepath, data):
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as e:
        print(f"Error saving {filepath}: {e}")
        return False

class FaceRecognitionApp:
   
    running: bool
    video_capture: any
    known_encodings: list
    known_names: list
    face_locations: list
    face_encodings: list
    face_names: list
    last_recognized: dict
    blocked_users: set
    attendance: dict
    clock_label: tk.Label
    video_label: tk.Label
    lbl_total: tk.Label
    lbl_ontime: tk.Label
    lbl_late: tk.Label
    listbox: tk.Listbox

    def __init__(self, root):
        self.root = root
        self.setup_window()
        self.init_data()
        self.build_interface()
        self.load_faces()
        self.start_clock()
   
    def setup_window(self):
        self.root.title("AI Face Recognition")
        self.root.geometry("1300x800")
        self.root.configure(bg="#f5f5f5")
        self.root.minsize(1000, 700)

    def init_data(self):
        self.running = False
        self.video_capture = None
        
        self.known_encodings = []
        self.known_names = []
        
        self.face_locations = []
        self.face_encodings = []
        self.face_names = []
        
        self.last_recognized = {}
        self.blocked_users = set(load_json(FILES['BLOCKED'], []))
        self.attendance = load_json(FILES['ATTENDANCE'], {})
        
        os.makedirs(FILES['FACES_DIR'], exist_ok=True)
    
    def build_interface(self):
        self.create_header()
        
        main = tk.Frame(self.root, bg="#f5f5f5")
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        
        self.create_camera_panel(main)
        
        self.create_control_panel(main)
    
    def create_header(self):
        header = tk.Frame(self.root, bg="white", height=60)
        header.pack(fill=tk.X)
        
        tk.Label(header, text="AI Face Recognition System", 
                font=('Arial', 20, 'bold'), bg="white", fg="#1976d2").pack(side=tk.LEFT, padx=20, pady=15)
        
        self.clock_label = tk.Label(header, text="", font=('Arial', 12), bg="white", fg="#666")
        self.clock_label.pack(side=tk.RIGHT, padx=20)
    
    def create_camera_panel(self, parent):
        left = tk.Frame(parent, bg="white", relief=tk.RIDGE, bd=1)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        
        tk.Label(left, text="Camera Realtime", font=('Arial', 14, 'bold'), 
                bg="white", fg="#333").pack(pady=10)
        
        self.video_label = tk.Label(left, bg="#000")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
    
    def create_control_panel(self, parent):
        right = tk.Frame(parent, bg="white", width=350, relief=tk.RIDGE, bd=1)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)
        
        tk.Label(right, text="STATISTICS", font=('Arial', 13, 'bold'), 
                bg="white", fg="#333").pack(pady=10)
        
        stats = tk.Frame(right, bg="white")
        stats.pack(fill=tk.X, padx=15, pady=5)
        
        self.lbl_total = tk.Label(stats, text="Checked-in: 0", font=('Arial', 11), 
                                 bg="white", anchor='w', fg="#555")
        self.lbl_total.pack(fill=tk.X, pady=2)
        
        self.lbl_ontime = tk.Label(stats, text="On Time: 0", font=('Arial', 11), 
                                  bg="white", anchor='w', fg="#4caf50")
        self.lbl_ontime.pack(fill=tk.X, pady=2)
        
        self.lbl_late = tk.Label(stats, text="Late: 0", font=('Arial', 11), 
                                bg="white", anchor='w', fg="#ff9800")
        self.lbl_late.pack(fill=tk.X, pady=2)
        
        tk.Frame(right, height=1, bg="#e0e0e0").pack(fill=tk.X, padx=15, pady=10)
        
        tk.Label(right, text="EMPLOYEES", font=('Arial', 13, 'bold'), 
                bg="white", fg="#333").pack(pady=5)
        
        self.listbox = tk.Listbox(right, font=('Arial', 10), height=8, 
                                 selectmode=tk.SINGLE, bd=1, relief=tk.SOLID)
        self.listbox.pack(fill=tk.BOTH, padx=15, pady=5, expand=True)
        
        tk.Button(right, text="DELETE EMPLOYEE", command=self.delete_user, 
                 bg="#f44336", fg="white", font=('Arial', 10, 'bold'), 
                 relief=tk.FLAT, cursor="hand2").pack(fill=tk.X, padx=15, pady=5)
        
        tk.Frame(right, height=1, bg="#e0e0e0").pack(fill=tk.X, padx=15, pady=10)
        
        tk.Button(right, text="START", command=self.start_recognition, 
                 bg="#4caf50", fg="white", font=('Arial', 11, 'bold'), 
                 relief=tk.FLAT, cursor="hand2").pack(fill=tk.X, padx=15, pady=3)
        
        tk.Button(right, text="STOP", command=self.stop_recognition, 
                 bg="#ff5722", fg="white", font=('Arial', 11, 'bold'), 
                 relief=tk.FLAT, cursor="hand2").pack(fill=tk.X, padx=15, pady=3)
        
        tk.Button(right, text="ADD EMPLOYEE", command=self.add_user_dialog, 
                 bg="#2196f3", fg="white", font=('Arial', 11, 'bold'), 
                 relief=tk.FLAT, cursor="hand2").pack(fill=tk.X, padx=15, pady=3)
        
        tk.Button(right, text="RELOAD", command=self.load_faces, 
                 bg="#9c27b0", fg="white", font=('Arial', 11, 'bold'), 
                 relief=tk.FLAT, cursor="hand2").pack(fill=tk.X, padx=15, pady=3)
        
        tk.Frame(right, height=1, bg="#e0e0e0").pack(fill=tk.X, padx=15, pady=10)
        
        tk.Button(right, text="EXPORT EXCEL", command=self.export_excel, 
                 bg="#2e7d32", fg="white", font=('Arial', 14, 'bold'), 
                 relief=tk.FLAT, cursor="hand2", height=2).pack(fill=tk.X, padx=15, pady=10)
    
    def load_faces(self):
        self.known_encodings.clear()
        self.known_names.clear()
        
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        for filename in os.listdir(FILES['FACES_DIR']):
            name, ext = os.path.splitext(filename)
            
            if ext.lower() not in valid_exts or name in self.blocked_users:
                continue
            
            filepath = os.path.join(FILES['FACES_DIR'], filename)
            
            try:
                image = face_recognition.load_image_file(filepath)
                encodings = face_recognition.face_encodings(image)
                
                if encodings:
                    self.known_encodings.append(encodings[0])
                    self.known_names.append(name)
            except Exception as e:
                print(f"Error loading {filename}: {e}")
        
        self.listbox.delete(0, tk.END)
        for name in sorted(self.known_names):
            self.listbox.insert(tk.END, name)
        
        print(f"Loaded {len(self.known_names)} faces")
    
    def start_recognition(self):
        if not self.known_encodings:
            messagebox.showerror("Error", 
                "NO DATA!\n\nPlease add employees first.")
            return
        
        if self.running:
            return
        
        self.running = True
        
        self.video_capture = None
        for i in [2, 1, 3, 0]:
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.read(); cap.read(); cap.read()
                if cap.read()[0]:
                    self.video_capture = cap
                    break
            cap.release()
            
        if self.video_capture is None:
            self.video_capture = cv2.VideoCapture(0, cv2.CAP_V4L2)
        
        if not self.video_capture.isOpened():
            messagebox.showerror("Error", "Cannot open camera!")
            self.running = False
            return
        
        threading.Thread(target=self.recognition_loop, daemon=True).start()
    
    def stop_recognition(self):
        self.running = False
        if self.video_capture:
            try:
                self.video_capture.release()
            except:
                pass
            self.video_capture = None
    
    def recognition_loop(self):
        frame_count = 0
        
        while self.running:
            ret, frame = self.video_capture.read()
            if not ret:
                break
            
            frame_count += 1
            
            if frame_count % 3 == 0:
                self.process_frame(frame)
            
            self.draw_results(frame)
            
            self.display_frame(frame)
        
        self.stop_recognition()
    
    def process_frame(self, frame):
        small = cv2.resize(frame, (0, 0), fx=CONFIG['FRAME_SCALE'], fy=CONFIG['FRAME_SCALE'])
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        
        self.face_locations = face_recognition.face_locations(rgb, model=CONFIG['FACE_MODEL'])
        self.face_encodings = face_recognition.face_encodings(rgb, self.face_locations)
        
        self.face_names = []
        now = datetime.now()
        
        for encoding in self.face_encodings:
            name, confidence = self.identify_face(encoding)
            
            if confidence >= CONFIG['MIN_CONFIDENCE']:
                if name in self.blocked_users:
                    self.face_names.append(("BLOCKED", 0))
                    continue
                
                self.handle_attendance(name, now)
                self.face_names.append((name, confidence))
            else:
                self.face_names.append(("Unknown", confidence))
    
    def identify_face(self, encoding):
        if not self.known_encodings:
            return "Unknown", 0.0
        
        matches = face_recognition.compare_faces(self.known_encodings, encoding, CONFIG['TOLERANCE'])
        distances = face_recognition.face_distance(self.known_encodings, encoding)
        
        if len(distances) == 0:
            return "Unknown", 0.0
        
        best_idx = np.argmin(distances)
        
        if matches[best_idx]:
            confidence = calculate_confidence(distances[best_idx])
            return self.known_names[best_idx], confidence
        
        return "Unknown", 0.0
    
    def handle_attendance(self, name, now):
        if name in self.last_recognized:
            elapsed = (now - self.last_recognized[name]).total_seconds()
            if elapsed < CONFIG['COOLDOWN_SECONDS']:
                return
        
        self.last_recognized[name] = now
        
        date_key = now.strftime('%Y-%m-%d')
        time_str = now.strftime('%H:%M:%S')
        
        if name not in self.attendance:
            self.attendance[name] = {}
        
        if date_key not in self.attendance[name]:
            self.attendance[name][date_key] = {'times': [time_str]}
            save_json(FILES['ATTENDANCE'], self.attendance)
            self.root.after(0, lambda: messagebox.showinfo("Success", f"{name}\nCheck-in Success!"))
        else:
            self.attendance[name][date_key]['times'].append(time_str)
            save_json(FILES['ATTENDANCE'], self.attendance)
    
    def draw_results(self, frame):
        if not self.face_locations:
            cv2.rectangle(frame, (20, 20), (500, 80), (0, 0, 255), -1)
            cv2.putText(frame, "NO FACE DETECTED", (30, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            return
        
        scale = 1.0 / CONFIG['FRAME_SCALE']
        
        for (top, right, bottom, left), (name, conf) in zip(self.face_locations, self.face_names):
            top = int(top * scale)
            right = int(right * scale)
            bottom = int(bottom * scale)
            left = int(left * scale)
            
            if name == "Unknown":
                color = (0, 0, 255)
                text = "FAILED"
            elif name == "BLOCKED":
                color = (128, 0, 128)
                text = "DELETED"
            else:
                color = (0, 255, 0)
                text = f"SUCCESS: {name}"
            
            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
            
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
            cv2.rectangle(frame, (left, bottom + 5), 
                         (left + text_size[0] + 20, bottom + 50), color, -1)
            
            cv2.putText(frame, text, (left + 10, bottom + 38), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    
    def display_frame(self, frame):
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            
            w, h = img.size
            max_w = self.video_label.winfo_width() or 800
            max_h = self.video_label.winfo_height() or 600
            
            if max_w > 0 and max_h > 0:
                scale = min(max_w / w, max_h / h)
                new_w = int(w * scale)
                new_h = int(h * scale)
                img = img.resize((new_w, new_h), Image.LANCZOS)
            
            photo = ImageTk.PhotoImage(img)
            self.video_label.photo = photo
            self.video_label.config(image=photo)
        except:
            pass
    
    def start_clock(self):
        self.update_clock()
        self.update_stats()
    
    def update_clock(self):
        now = datetime.now().strftime("%H:%M:%S  %d/%m/%Y")
        self.clock_label.config(text=now)
        self.root.after(1000, self.update_clock)
    
    def update_stats(self):
        today = datetime.now().strftime('%Y-%m-%d')
        total, ontime, late = 0, 0, 0
        
        for name in self.known_names:
            if name in self.attendance and today in self.attendance[name]:
                total += 1
                times = self.attendance[name][today]['times']
                if times:
                    first = datetime.strptime(times[0], '%H:%M:%S').time()
                    if first <= CONFIG['ONTIME_END']:
                        ontime += 1
                    else:
                        late += 1
        
        self.lbl_total.config(text=f"Checked-in: {total}")
        self.lbl_ontime.config(text=f"On Time: {ontime}")
        self.lbl_late.config(text=f"Late: {late}")
        
        self.root.after(5000, self.update_stats)
    
    def export_excel(self):
        if not self.attendance:
            messagebox.showinfo("Info", "No attendance data!")
            return
        
        data = []
        for name, dates in self.attendance.items():
            for date, info in dates.items():
                times = sorted(info['times'])
                if not times:
                    continue
                
                gio_vao = times[0]
                gio_ra = times[-1]
                
                try:
                    t1 = datetime.strptime(f"{date} {gio_vao}", '%Y-%m-%d %H:%M:%S')
                    t2 = datetime.strptime(f"{date} {gio_ra}", '%Y-%m-%d %H:%M:%S')
                    hours = round((t2 - t1).total_seconds() / 3600, 2)
                except:
                    hours = 0
                
                data.append({
                    'Name': name,
                    'Date': date,
                    'In': gio_vao,
                    'Out': gio_ra,
                    'Hours': hours
                })
        
        if not data:
            messagebox.showinfo("Info", "No data!")
            return
        
        df = pd.DataFrame(data).sort_values(['Date', 'Name'])
        
        filename = f"Attendance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        filepath = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel Files", "*.xlsx")],
            initialfile=filename
        )
        
        if filepath:
            try:
                df.to_excel(filepath, index=False, engine='openpyxl')
                messagebox.showinfo("Success", f"Exported to:\n{filepath}")
            except Exception as e:
                messagebox.showerror("Error", f"Cannot export:\n{str(e)}")
    
    def delete_user(self):
        selection = self.listbox.curselection()
        if not selection:
            messagebox.showwarning("Warning", "Please select a user!")
            return
        
        name = self.listbox.get(selection[0])
        
        if not messagebox.askyesno("Confirm", 
            f"Delete user '{name}'?\n\nCannot undo this action!"):
            return
        
        self.blocked_users.add(name)
        save_json(FILES['BLOCKED'], list(self.blocked_users))
        
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            filepath = os.path.join(FILES['FACES_DIR'], f"{name}{ext}")
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except:
                    pass
        
        self.load_faces()
        messagebox.showinfo("Success", f"Deleted '{name}'!")
    
    def add_user_dialog(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Add User")
        dialog.geometry("350x180")
        dialog.configure(bg="white")
        dialog.resizable(False, False)
        
        tk.Label(dialog, text="Select Method:", font=("Arial", 13, "bold"), 
                bg="white").pack(pady=20)
        
        frame = tk.Frame(dialog, bg="white")
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        tk.Button(frame, text="CAMERA", command=lambda: [dialog.destroy(), self.add_from_camera()],
                 bg="#4caf50", fg="white", font=('Arial', 11, 'bold'), 
                 relief=tk.FLAT, cursor="hand2").pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        tk.Button(frame, text="FILE", command=lambda: [dialog.destroy(), self.add_from_file()],
                 bg="#2196f3", fg="white", font=('Arial', 11, 'bold'), 
                 relief=tk.FLAT, cursor="hand2").pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
    
    def add_from_file(self):
        filepath = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        
        if not filepath:
            return
        
        name = simpledialog.askstring("Input Name", 
            "Enter Name:\n(Ex: Nguyen_Van_A)")
        
        if not name:
            return
        
        if name in self.blocked_users:
            self.blocked_users.remove(name)
            save_json(FILES['BLOCKED'], list(self.blocked_users))
        
        ext = os.path.splitext(filepath)[1]
        dest = os.path.join(FILES['FACES_DIR'], f"{name}{ext}")
        
        try:
            shutil.copy(filepath, dest)
            self.load_faces()
            messagebox.showinfo("Success", f"Added '{name}'!")
        except Exception as e:
            messagebox.showerror("Error", f"Failed:\n{str(e)}")
    
    def add_from_camera(self):
        name = simpledialog.askstring("Input Name", 
            "Enter Name:\n(Ex: Nguyen_Van_A)")
        
        if not name:
            return
        
        was_running = self.running
        if was_running:
            self.stop_recognition()
        
        self.camera_capture_window(name, was_running)
    
    def camera_capture_window(self, name, restart_after):
        win = tk.Toplevel(self.root)
        win.title(f"Capture: {name}")
        win.geometry("720x600")
        win.configure(bg="#f5f5f5")
        
        tk.Label(win, text=f"Capturing: {name}", 
                font=("Arial", 14, "bold"), bg="#f5f5f5", fg="#1976d2").pack(pady=10)
        
        video_lbl = tk.Label(win, bg="#000")
        video_lbl.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)
        
        cap = None
        for i in [2, 1, 3, 0]:
            temp_cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            if temp_cap.isOpened():
                temp_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                temp_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                temp_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                temp_cap.read(); temp_cap.read(); temp_cap.read()
                if temp_cap.read()[0]:
                    cap = temp_cap
                    break
            temp_cap.release()
            
        if cap is None:
            cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot open camera!")
            win.destroy()
            if restart_after:
                self.start_recognition()
            return
        
        def update_preview():
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                photo = ImageTk.PhotoImage(img)
                video_lbl.photo = photo
                video_lbl.frame = frame
                video_lbl.config(image=photo)
            
            if win.winfo_exists():
                win.after(10, update_preview)
        
        def capture():
            if hasattr(video_lbl, 'frame'):
                filepath = os.path.join(FILES['FACES_DIR'], f"{name}.jpg")
                cv2.imwrite(filepath, video_lbl.frame)
                
                cap.release()
                win.destroy()
                
                if name in self.blocked_users:
                    self.blocked_users.remove(name)
                    save_json(FILES['BLOCKED'], list(self.blocked_users))
                
                self.load_faces()
                
                if restart_after:
                    self.start_recognition()
                
                messagebox.showinfo("Success", f"Added '{name}'!")
        
        btn_frame = tk.Frame(win, bg="#f5f5f5")
        btn_frame.pack(fill=tk.X, pady=10)
        
        tk.Button(btn_frame, text="CAPTURE", command=capture,
                 bg="#2e7d32", fg="white", font=('Arial', 13, 'bold'), 
                 relief=tk.FLAT, cursor="hand2", height=2).pack(fill=tk.X, padx=20)
        
        update_preview()
        
        def on_close():
            cap.release()
            win.destroy()
            if restart_after:
                self.start_recognition()
        
        win.protocol("WM_DELETE_WINDOW", on_close)

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()
