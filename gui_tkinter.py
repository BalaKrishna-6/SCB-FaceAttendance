"""
Tkinter desktop GUI for the facial attendance system.

Run locally with:
    pip install opencv-contrib-python pandas numpy pillow
    python gui_tkinter.py

This gives a real live camera preview (unlike the Streamlit snapshot flow)
with three modes: Add Person, Train, Take Attendance -- plus a table view
of today's attendance.
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import cv2
from PIL import Image, ImageTk

import attendance_core as ac


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face Attendance")
        self.geometry("980x640")
        self.configure(bg="#1e1e2e")

        self.cam = None
        self.mode = None          # "add" | "recognize" | None
        self.person_name = None
        self.captured = 0
        self.recognizer = None
        self.running = False

        self._build_layout()
        self._refresh_people_list()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- UI LAYOUT ----------
    def _build_layout(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TButton", font=("Segoe UI", 11), padding=8)
        style.configure("TLabel", background="#1e1e2e", foreground="white", font=("Segoe UI", 11))
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"))

        left = tk.Frame(self, bg="#1e1e2e")
        left.pack(side="left", fill="y", padx=16, pady=16)

        ttk.Label(left, text="Face Attendance", style="Header.TLabel").pack(pady=(0, 16), anchor="w")

        ttk.Button(left, text="➕ Add Person", command=self._start_add_person).pack(fill="x", pady=4)
        ttk.Button(left, text="🧠 Train Model", command=self._train_model).pack(fill="x", pady=4)
        ttk.Button(left, text="📷 Start Attendance", command=self._start_recognition).pack(fill="x", pady=4)
        ttk.Button(left, text="⏹ Stop Camera", command=self._stop_camera).pack(fill="x", pady=4)

        ttk.Label(left, text="Enrolled people:", style="TLabel").pack(pady=(20, 4), anchor="w")
        self.people_box = tk.Listbox(left, width=28, height=14, bg="#2a2a3d", fg="white",
                                      borderwidth=0, highlightthickness=0)
        self.people_box.pack(fill="both", expand=True)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(left, textvariable=self.status_var, wraplength=240).pack(pady=(12, 0), anchor="w")

        right = tk.Frame(self, bg="#000000")
        right.pack(side="right", fill="both", expand=True, padx=16, pady=16)
        self.video_label = tk.Label(right, bg="black")
        self.video_label.pack(fill="both", expand=True)

    def _refresh_people_list(self):
        self.people_box.delete(0, tk.END)
        for p in ac.list_known_people():
            self.people_box.insert(tk.END, p)

    # ---------- CAMERA CONTROL ----------
    def _ensure_camera(self):
        if self.cam is None:
            self.cam = cv2.VideoCapture(ac.CAMERA_INDEX)
        return self.cam

    def _stop_camera(self):
        self.running = False
        self.mode = None
        if self.cam is not None:
            self.cam.release()
            self.cam = None
        self.video_label.configure(image="")
        self.status_var.set("Camera stopped.")

    def _on_close(self):
        self._stop_camera()
        self.destroy()

    # ---------- ADD PERSON ----------
    def _start_add_person(self):
        name = simpledialog.askstring("Add Person", "Enter person's name:")
        if not name or not name.strip():
            return
        self.person_name = name.strip()
        self.captured = 0
        self.mode = "add"
        self._ensure_camera()
        self.running = True
        self.status_var.set(f"Capturing photos for {self.person_name}: 0/{ac.IMAGES_PER_PERSON}")
        self._loop()

    # ---------- TRAIN ----------
    def _train_model(self):
        people = ac.list_known_people()
        if not people:
            messagebox.showinfo("Train Model", "No one enrolled yet. Add a person first.")
            return
        self.status_var.set("Training...")
        self.update_idletasks()

        def worker():
            try:
                n_people, n_faces = ac.train_model()
                self.status_var.set(f"Trained on {n_people} people, {n_faces} images.")
            except ValueError as e:
                self.status_var.set(str(e))

        threading.Thread(target=worker, daemon=True).start()

    # ---------- RECOGNIZE ----------
    def _start_recognition(self):
        try:
            self.recognizer = ac.Recognizer()
        except FileNotFoundError as e:
            messagebox.showerror("Not trained", str(e))
            return
        self.mode = "recognize"
        self._ensure_camera()
        self.running = True
        self.status_var.set("Recognizing faces... press 'Stop Camera' to end.")
        self._loop()

    # ---------- MAIN LOOP (Tkinter-friendly, via .after) ----------
    def _loop(self):
        if not self.running or self.cam is None:
            return

        ret, frame = self.cam.read()
        if not ret:
            self.status_var.set("Could not read from camera.")
            self.running = False
            return

        if self.mode == "add":
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boxes = ac.detect_faces(frame)
            for box in boxes:
                if self.captured >= ac.IMAGES_PER_PERSON:
                    break
                face = ac.normalize_face(gray_full, box)
                if face is None:
                    continue
                user_dir = os.path.join(ac.DATASET_DIR, self.person_name)
                os.makedirs(user_dir, exist_ok=True)
                self.captured += 1
                cv2.imwrite(os.path.join(user_dir, f"{self.person_name}_{self.captured}.jpg"), face)
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            self.status_var.set(f"Capturing photos for {self.person_name}: "
                                 f"{self.captured}/{ac.IMAGES_PER_PERSON}")
            if self.captured >= ac.IMAGES_PER_PERSON:
                self.running = False
                self._refresh_people_list()
                self.status_var.set(f"Done. Captured {self.captured} photos for {self.person_name}. "
                                     f"Train the model next.")

        elif self.mode == "recognize" and self.recognizer is not None:
            frame, results = self.recognizer.predict_frame(frame, mark=True)
            for name, conf, box, just_marked in results:
                if just_marked:
                    self.status_var.set(f"✅ Marked attendance for {name}")

        # render frame in the tkinter label
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self.video_label.imgtk = img
        self.video_label.configure(image=img)

        if self.running:
            self.after(15, self._loop)


if __name__ == "__main__":
    App().mainloop()
