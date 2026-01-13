import os
import sys
import subprocess
import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
from PIL import Image, ImageTk, ImageOps
import numpy as np
from tkinter import font as tkfont
from collections import Counter, defaultdict  # for majority voting

PROBE_RANGE = 16
FRAME_INTERVAL = 30  # ms
FOCUS_MIN, FOCUS_MAX = 0, 255  # typical UVC range

def enumerate_cameras(max_index=PROBE_RANGE):
    cams = []
    for idx in range(max_index):
        dev = f"/dev/video{idx}"
        if not os.path.exists(dev):
            continue
        cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        if cap is None or not cap.isOpened():
            continue
        cap.release()
        name_path = f"/sys/class/video4linux/video{idx}/name"
        try:
            with open(name_path, "r", encoding="utf-8", errors="ignore") as f:
                name = f.read().strip() or f"Camera {idx}"
        except Exception:
            name = f"Camera {idx}"
        cams.append({"idx": idx, "name": name, "dev": dev})
    return cams

def resize_cover(pil_img, target_w, target_h):
    sw, sh = pil_img.size
    if sw <= 0 or sh <= 0 or target_w <= 0 or target_h <= 0:
        return pil_img
    scale = max(target_w / sw, target_h / sh)
    nw, nh = int(sw * scale), int(sh * scale)
    img = pil_img.resize((nw, nh), Image.BICUBIC)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    right = left + target_w
    bottom = top + target_h
    return img.crop((left, top, right, bottom))

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SmartQA — Real-Time Vision Classifier")
        self.geometry("1100x680")

        # ---------- Global fonts ----------
        default_font = tkfont.nametofont("TkDefaultFont")
        default_font.configure(family="Helvetica", size=12, weight="normal")
        tkfont.nametofont("TkTextFont").configure(family="Helvetica", size=12)
        tkfont.nametofont("TkFixedFont").configure(family="Courier New", size=12)

        # ---------- Layout ----------
        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # Left: video
        self.video_label = tk.Label(self, bg="#111", fg="#bbb", text="No camera streaming",
                                    bd=0, highlightthickness=0)
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        # Right: controls column
        right = ttk.Frame(self)
        right.grid(row=0, column=1, sticky="nsew", padx=12, pady=12)
        right.columnconfigure(0, weight=1)

        # ==================== Logo Section ===============================
        self.logo_path = "logo.png"  # change if needed

        logo_frame = ttk.Frame(right)
        logo_frame.grid(row=6, column=0, sticky="s", pady=(10, 0))

        def _load_logo(path, max_w=300, max_h=160, allow_upscale=False, hidpi_crisp=False):
            """
            Load logo with aspect ratio preserved.
            - If allow_upscale=False: never enlarge small images (prevents pixelation).
            - If hidpi_crisp=True: render @2x then downscale for extra sharpness.
            """
            img = Image.open(path).convert("RGBA")
            w, h = img.size

            scale_w = max_w / w
            scale_h = max_h / h
            scale = min(scale_w, scale_h)

            if not allow_upscale:
                scale = min(1.0, scale)  # never enlarge

            target_w = max(1, int(round(w * scale)))
            target_h = max(1, int(round(h * scale)))

            if hidpi_crisp and scale < 1.0:
                oversample = 2
                tmp = img.resize((target_w * oversample, target_h * oversample), Image.LANCZOS)
                img = tmp.resize((target_w, target_h), Image.LANCZOS)
            else:
                if target_w != w or target_h != h:
                    img = img.resize((target_w, target_h), Image.LANCZOS)

            return ImageTk.PhotoImage(img)

        try:
            self.logo_tk = _load_logo(self.logo_path, max_w=200, max_h=160,
                                      allow_upscale=False, hidpi_crisp=True)
            self.logo_label = tk.Label(logo_frame, image=self.logo_tk, bg="#ffffff")
            self.logo_label.pack(anchor="center")
        except Exception as e:
            # log will be defined later, but this is fine (method lookup is dynamic)
            print(f"⚠️ Could not load logo: {e}")

        # ==================== Section 1: Camera Settings ====================
        cam_frame = ttk.LabelFrame(right, text="Camera Settings")
        cam_frame.grid(row=0, column=0, sticky="ew", pady=(0,10))
        cam_frame.columnconfigure(0, weight=1)

        ttk.Label(cam_frame, text="Camera").grid(row=0, column=0, sticky="w", pady=(6,4), padx=8)
        self.camera_combo = ttk.Combobox(cam_frame, state="readonly")
        self.camera_combo.grid(row=1, column=0, sticky="ew", padx=8)

        btn_row_cam = ttk.Frame(cam_frame)
        btn_row_cam.grid(row=2, column=0, sticky="ew", padx=8, pady=(8,8))
        btn_row_cam.columnconfigure((0,1,2), weight=1)
        self.refresh_btn = ttk.Button(btn_row_cam, text="Refresh", command=self.populate_cameras)
        self.start_btn   = ttk.Button(btn_row_cam, text="Start",   command=self.start_stream)
        self.stop_btn    = ttk.Button(btn_row_cam, text="Stop",    command=self.stop_stream, state="disabled")
        self.refresh_btn.grid(row=0, column=0, sticky="ew", padx=(0,4))
        self.start_btn.grid(row=0, column=1, sticky="ew", padx=4)
        self.stop_btn.grid(row=0, column=2, sticky="ew", padx=(4,0))

        # Autofocus + Focus slider
        focus_frame = ttk.Frame(cam_frame)
        focus_frame.grid(row=3, column=0, sticky="ew", padx=8, pady=(0,8))
        focus_frame.columnconfigure(0, weight=1)

        self.autofocus_var = tk.BooleanVar(value=True)  # default ON
        self.chk_autofocus = ttk.Checkbutton(
            focus_frame, text="Autofocus", variable=self.autofocus_var, command=self._on_autofocus_toggle
        )
        self.chk_autofocus.grid(row=0, column=0, sticky="w")

        focus_row = ttk.Frame(focus_frame)
        focus_row.grid(row=1, column=0, sticky="ew", pady=(6,0))
        focus_row.columnconfigure(0, weight=1)
        ttk.Label(focus_row, text="Focus").grid(row=0, column=0, sticky="w")
        self.focus_val_lbl = ttk.Label(focus_row, text="-")
        self.focus_val_lbl.grid(row=0, column=1, sticky="e")

        self.focus_var = tk.IntVar(value=0)
        self.sld_focus = ttk.Scale(
            focus_frame, from_=FOCUS_MIN, to=FOCUS_MAX, orient="horizontal",
            command=self._on_focus_change
        )
        self.sld_focus.state(["disabled"])  # disabled until AF is OFF
        self.sld_focus.grid(row=2, column=0, sticky="ew")

        # ==================== Section 2: Model Loading ======================
        model_frame = ttk.LabelFrame(right, text="Model Loading")
        model_frame.grid(row=1, column=0, sticky="ew", pady=(0,10))
        model_frame.columnconfigure(0, weight=1)

        ttk.Label(model_frame, text="Model (.h5)").grid(row=0, column=0, sticky="w", pady=(6,2), padx=8)
        model_row = ttk.Frame(model_frame); model_row.grid(row=1, column=0, sticky="ew", padx=8)
        model_row.columnconfigure(0, weight=1)
        self.model_path_var = tk.StringVar()
        self.model_entry = ttk.Entry(model_row, textvariable=self.model_path_var, state="readonly")
        self.model_entry.grid(row=0, column=0, sticky="ew")
        ttk.Button(model_row, text="Browse", command=self.load_model_file).grid(row=0, column=1, padx=(6,0))

        ttk.Label(model_frame, text="Labels (.txt)").grid(row=2, column=0, sticky="w", pady=(10,2), padx=8)
        labels_row = ttk.Frame(model_frame); labels_row.grid(row=3, column=0, sticky="ew", padx=8)
        labels_row.columnconfigure(0, weight=1)
        self.labels_path_var = tk.StringVar()
        self.labels_entry = ttk.Entry(labels_row, textvariable=self.labels_path_var, state="readonly")
        self.labels_entry.grid(row=0, column=0, sticky="ew")
        ttk.Button(labels_row, text="Browse", command=self.load_labels_file).grid(row=0, column=1, padx=(6,0))

        self.classify_btn = ttk.Button(model_frame, text="Classify (current frame)", command=self.classify_frame)
        self.classify_btn.grid(row=4, column=0, sticky="ew", padx=8, pady=(12,10))

        # ==================== Section 3: Robot Buttons ======================
        robot_frame = ttk.LabelFrame(right, text="Robot Buttons")
        robot_frame.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        robot_frame.columnconfigure(0, weight=1)

        self.btn_robot_home = ttk.Button(robot_frame, text="Robot Home", command=self.run_robot_home)
        self.btn_robot_classifier = ttk.Button(robot_frame, text="Robot Classifier", command=self.run_robot_classifier)
        self.btn_robot_sorter = ttk.Button(robot_frame, text="Robot Sorter", command=self.run_robot_sorter)

        self.btn_robot_home.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 4))
        self.btn_robot_classifier.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 4))
        self.btn_robot_sorter.grid(row=2, column=0, sticky="ew", padx=8, pady=(0, 8))

        # ==================== Standalone Reset ==============================
        self.btn_reset = ttk.Button(right, text="Reset", command=self.reset_app)
        self.btn_reset.grid(row=3, column=0, sticky="ew", pady=(0,10))

        # ==================== Status & Result ===============================
        status_frame = ttk.LabelFrame(right, text="Status")
        status_frame.grid(row=4, column=0, sticky="nsew")
        status_frame.columnconfigure(0, weight=1)
        status_frame.rowconfigure(0, weight=1)

        self.status = tk.Text(status_frame, height=8, wrap="word")
        self.status.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        result_frame = ttk.LabelFrame(right, text="Classification Result")
        result_frame.grid(row=5, column=0, sticky="ew", pady=(10,0))
        result_frame.columnconfigure(0, weight=1)
        self.result_box = tk.Label(result_frame, text="—", anchor="center",
                                   relief="groove", bg="#222", fg="#eee", height=3)
        self.result_box.grid(row=0, column=0, sticky="ew", padx=8, pady=8)

        # ---- State ----
        self.cap = None
        self._tk_img = None
        self._after_id = None
        self.cameras = []
        self.model = None
        self.class_names = None

        # Async logging support for robot scripts
        self.log_queue = queue.Queue()
        self._log_poller_id = None

        # Populate + close handling
        self.populate_cameras()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------- Prediction helpers ----------
    def _predict_current_frame(self):
        """Return (label, confidence) using current camera & loaded model/labels. Raises on problems."""
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        if self.class_names is None:
            raise RuntimeError("Labels not loaded.")
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Camera not streaming.")

        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Failed to grab frame for classification.")

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGB")
        image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
        image_array = np.asarray(image)
        normalized = (image_array.astype(np.float32) / 127.5) - 1.0
        data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        data[0] = normalized

        prediction = self.model.predict(data, verbose=0)
        index = int(np.argmax(prediction))
        label = self.class_names[index] if 0 <= index < len(self.class_names) else f"class_{index}"
        conf = float(prediction[0][index])
        return label, conf

    def _predict_majority_frames(self, n=10):
        """
        Grab n frames, run the model, and return (label, avg_conf, counts_dict).
        Tie-breaker: higher average confidence among tied labels.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        if self.class_names is None:
            raise RuntimeError("Labels not loaded.")
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Camera not streaming.")

        votes = []
        confs = defaultdict(list)

        for i in range(n):
            ok, frame = self.cap.read()
            if not ok:
                continue

            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGB")
            image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
            arr = np.asarray(image)
            norm = (arr.astype(np.float32) / 127.5) - 1.0
            data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
            data[0] = norm

            pred = self.model.predict(data, verbose=0)
            idx = int(np.argmax(pred))
            label = self.class_names[idx] if 0 <= idx < len(self.class_names) else f"class_{idx}"
            conf = float(pred[0][idx])

            votes.append(label)
            confs[label].append(conf)

            if i % 2 == 0:
                self.update_idletasks()

        if not votes:
            raise RuntimeError("No frames captured for voting.")

        counts = Counter(votes)

        def key_fn(lbl):
            return (counts[lbl], np.mean(confs[lbl]))

        best_label = max(counts.keys(), key=key_fn)
        best_conf = float(np.mean(confs[best_label]))
        return best_label, best_conf, counts

    def _run_script_sequence_async(self, scripts, friendly_name, preface=None):
        """
        scripts: list of tuples [(script_path, display_name), ...]
        Runs each script sequentially, streaming stdout/stderr live.
        Stops on first failure. Re-enables robot buttons at end.
        """
        self._disable_robot_actions()
        if preface:
            self.log(preface)
        self.log(f"⚙️ {friendly_name} started ...")

        def _worker():
            try:
                for spath, dname in scripts:
                    self.log_queue.put(("log", f" Running: {dname} ({spath})"))
                    proc = subprocess.Popen(
                        [sys.executable, "-u", spath],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1
                    )

                    def _read_pipe(pipe, tag):
                        for line in iter(pipe.readline, ''):
                            if line:
                                self.log_queue.put(("log", f"{tag}({dname}): {line.rstrip()}"))
                        pipe.close()

                    t_out = threading.Thread(target=_read_pipe, args=(proc.stdout, "OUT"), daemon=True)
                    t_err = threading.Thread(target=_read_pipe, args=(proc.stderr, "ERR"), daemon=True)
                    t_out.start()
                    t_err.start()

                    rc = proc.wait()
                    t_out.join(timeout=1.0)
                    t_err.join(timeout=1.0)

                    if rc != 0:
                        self.log_queue.put(("log", f"❌ {dname} failed (exit code {rc})"))
                        self.log_queue.put(("done", (rc, friendly_name)))
                        return

                self.log_queue.put(("done", (0, friendly_name)))
            except Exception as e:
                self.log_queue.put(("log", f"ERROR in {friendly_name}: {e}"))
                self.log_queue.put(("done", (1, friendly_name)))

        threading.Thread(target=_worker, daemon=True).start()
        self._start_log_poller()

    def run_robot_sorter(self):
        """
        1) Capture multiple frames and classify using majority vote
        2) Run: Pick_Sample.py -> Group_A.py or Group_B.py -> Move_home.py
        Keeps camera streaming and streams logs into Status.
        """
        if self.model is None or self.class_names is None:
            messagebox.showwarning("Robot Sorter", "Load model and labels first.")
            self.log("Robot Sorter aborted: model/labels missing.")
            return
        if self.cap is None or not self.cap.isOpened():
            messagebox.showwarning("Robot Sorter", "Start the camera first.")
            self.log("Robot Sorter aborted: camera not streaming.")
            return

        try:
            label, conf, counts = self._predict_majority_frames(n=10)
            total = sum(counts.values())
            self.log(f"Sorter (10-frame vote): {label} "
                     f"[votes {counts[label]}/{total}, avg conf {conf:.2f}]")
        except Exception as e:
            messagebox.showerror("Robot Sorter", f"Prediction failed:\n{e}")
            self.log(f"Robot Sorter prediction error: {e}")
            return

        lab_norm = str(label).strip().lower()
        is_group_a = ("0 class 1" in lab_norm) or ("group a" in lab_norm) or (lab_norm.endswith(" a"))
        is_group_b = ("0 class 2" in lab_norm) or ("group b" in lab_norm) or (lab_norm.endswith(" b"))

        if not (is_group_a or is_group_b):
            if lab_norm.startswith("0") and "1" in " ".join([ln.lower() for ln in self.class_names]):
                is_group_a = True
            elif lab_norm.startswith("1") and "0" in " ".join([ln.lower() for ln in self.class_names]):
                is_group_b = True

        if is_group_a:
            group_name = "Group A"
            mid_script = ("Group_A.py", "Group A Action")
        elif is_group_b:
            group_name = "Group B"
            mid_script = ("Group_B.py", "Group B Action")
        else:
            messagebox.showwarning("Robot Sorter", f"Could not map label '{label}' to Group A/B.")
            self.log(f"Robot Sorter aborted: unmapped label '{label}'.")
            return

        scripts = [
            ("Pick_Sample.py", "Pick Sample"),
            mid_script,
            ("Move_scan.py", "Move Classifier"),
        ]
        preface = f" Routing to {group_name} based on label '{label}' (conf {conf:.2%})."

        self._run_script_sequence_async(scripts, "Robot Sorter Pipeline", preface=preface)

    def log(self, msg):
        self.status.insert("end", msg + "\n")
        self.status.see("end")

    def populate_cameras(self):
        current = self.camera_combo.get()
        self.cameras = enumerate_cameras()
        if not self.cameras:
            self.camera_combo["values"] = ["No cameras found"]
            self.camera_combo.set("No cameras found")
            self.start_btn["state"] = "disabled"
            self.log("No cameras found under /dev/video0..%d" % (PROBE_RANGE - 1))
            return

        display = [f"{c['name']} ({c['dev']})" for c in self.cameras]
        self.camera_combo["values"] = display
        if current in display:
            self.camera_combo.set(current)
        else:
            self.camera_combo.current(0)
        self.start_btn["state"] = "normal"
        self.log("Detected: " + ", ".join(display))

    def _selected_index(self):
        sel = self.camera_combo.get()
        if not sel or sel == "No cameras found":
            return None
        try:
            return self.cameras[self.camera_combo.current()]["idx"]
        except Exception:
            return None

    # ---------- Camera ----------
    def _pick_backend(self):
        if sys.platform.startswith("linux"):
            return cv2.CAP_V4L2
        if sys.platform.startswith("win"):
            return cv2.CAP_DSHOW
        if sys.platform.startswith("darwin"):
            return cv2.CAP_AVFOUNDATION
        return 0  # default

    def start_stream(self):
        idx = self._selected_index()
        if idx is None:
            messagebox.showwarning("Camera", "No camera selected.")
            return

        self.stop_stream()
        backend = self._pick_backend()
        self.cap = cv2.VideoCapture(idx, backend)

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not self.cap or not self.cap.isOpened():
            self.cap = None
            self.log(f"Failed to open camera index {idx}")
            messagebox.showerror("Camera", f"Failed to open camera index {idx}.")
            return

        try:
            af = int(self.cap.get(cv2.CAP_PROP_AUTOFOCUS))
            self.autofocus_var.set(True if af == 1 else False)
        except Exception:
            self.autofocus_var.set(True)

        try:
            current_focus = self.cap.get(cv2.CAP_PROP_FOCUS)
            if current_focus < 0:
                current_focus = 0
        except Exception:
            current_focus = 0

        self.sld_focus.set(max(FOCUS_MIN, min(FOCUS_MAX, current_focus)))
        self.focus_val_lbl.configure(text=str(int(self.sld_focus.get())))
        self._apply_autofocus_state(initial=True)

        self.start_btn["state"] = "disabled"
        self.stop_btn["state"] = "normal"

        try:
            cam_info = [c for c in self.cameras if c["idx"] == idx][0]
            disp = f"{cam_info['name']} ({cam_info['dev']})"
        except Exception:
            disp = f"Camera {idx}"
        self.log(f"Streaming from {disp} ...")
        self._schedule_next_frame()

    def _schedule_next_frame(self):
        if self._after_id is not None:
            self.after_cancel(self._after_id)
        self._after_id = self.after(FRAME_INTERVAL, self._update_frame)

    def _update_frame(self):
        if not self.cap:
            return
        ok, frame = self.cap.read()
        if not ok:
            self.log("Frame read failed.")
            self.stop_stream()
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        tw = max(1, self.video_label.winfo_width())
        th = max(1, self.video_label.winfo_height())
        img_fit = resize_cover(img, tw, th)
        self._tk_img = ImageTk.PhotoImage(img_fit)
        self.video_label.configure(image=self._tk_img, text="")
        self._schedule_next_frame()

    def stop_stream(self):
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.start_btn["state"] = "normal" if self.cameras else "disabled"
        self.stop_btn["state"] = "disabled"
        self.video_label.configure(image="", text="No camera streaming")
        self._tk_img = None
        self.sld_focus.state(["disabled"])
        self.focus_val_lbl.configure(text="-")

    # ---------- Focus / AF handlers ----------
    def _on_autofocus_toggle(self):
        enabled = bool(self.autofocus_var.get())
        if self.cap and self.cap.isOpened():
            try:
                self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1 if enabled else 0)
            except Exception:
                pass
        if not enabled and self.cap and self.cap.isOpened():
            self._set_focus_from_slider()
        self._apply_autofocus_state()

    def _apply_autofocus_state(self, initial=False):
        if self.autofocus_var.get():
            self.sld_focus.state(["disabled"])
        else:
            self.sld_focus.state(["!disabled"])
            if initial and self.cap and self.cap.isOpened():
                self._set_focus_from_slider()

    def _on_focus_change(self, _val):
        val = int(float(_val))
        self.focus_val_lbl.configure(text=str(val))
        if self.cap and self.cap.isOpened() and not self.autofocus_var.get():
            try:
                self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                self.cap.set(cv2.CAP_PROP_FOCUS, val)
            except Exception:
                pass

    def _set_focus_from_slider(self):
        val = int(self.sld_focus.get())
        self.focus_val_lbl.configure(text=str(val))
        try:
            self.cap.set(cv2.CAP_PROP_FOCUS, val)
        except Exception:
            pass

    # ---------- Loaders ----------
    def load_model_file(self):
        path = filedialog.askopenfilename(
            title="Select Keras model (.h5)",
            filetypes=[("Keras Model", "*.h5"), ("All files", "*.*")]
        )
        if not path:
            return
        self.model_path_var.set(path)
        self.model = None
        try:
            self.log(f"Loading model: {os.path.basename(path)}")
            from tensorflow.keras.models import load_model
            self.model = load_model(path, compile=False)
            self.log("Model loaded.")
        except Exception as e:
            self.model = None
            messagebox.showerror("Model", f"Failed to load model:\n{e}")
            self.log(f"ERROR loading model: {e}")

    def load_labels_file(self):
        path = filedialog.askopenfilename(
            title="Select labels (.txt)",
            filetypes=[("Text", "*.txt"), ("All files", "*.*")]
        )
        if not path:
            return
        self.labels_path_var.set(path)
        self.class_names = None
        try:
            with open(path, "r") as f:
                self.class_names = [ln.strip() for ln in f.readlines() if ln.strip()]
            self.log(f"Loaded {len(self.class_names)} labels.")
        except Exception as e:
            self.class_names = None
            messagebox.showerror("Labels", f"Failed to load labels:\n{e}")
            self.log(f"ERROR loading labels: {e}")

    # ---------- Classification (10-frame majority) ----------
    def classify_frame(self, n_frames=10):
        if self.model is None and not self.model_path_var.get():
            messagebox.showwarning("Classify", "Model not loaded. Please load a .h5 model.")
            self.log("Classification aborted: model missing.")
            return
        if self.model is None:
            self.load_model_file()
            if self.model is None:
                return

        if self.class_names is None and not self.labels_path_var.get():
            messagebox.showwarning("Classify", "Labels not loaded. Please load a labels.txt file.")
            self.log("Classification aborted: labels missing.")
            return
        if self.class_names is None:
            self.load_labels_file()
            if self.class_names is None:
                return

        if self.cap is None or not self.cap.isOpened():
            messagebox.showwarning("Classify", "Camera not streaming. Start the camera first.")
            self.log("Classification aborted: camera not streaming.")
            return

        try:
            label, avg_conf, counts = self._predict_majority_frames(n=n_frames)
        except Exception as e:
            self.log(f"ERROR during majority classification: {e}")
            messagebox.showerror("Classify", f"Prediction error:\n{e}")
            return

        total = sum(counts.values())
        votes = counts[label]
        self.log(f"Predicted (majority of {total}): {label} "
                 f"[votes {votes}/{total}, avg conf {avg_conf:.2f}]")

        self.result_box.configure(
            text=f"Group: {label}\nVotes: {votes}/{total} | Avg conf: {avg_conf:.2%}",
            bg="#0b3", fg="white" if avg_conf >= 0.5 else "#111"
        )
        if avg_conf < 0.5:
            self.result_box.configure(bg="#555", fg="#eee")

    # ---------- Robot async helpers ----------
    def _disable_robot_actions(self):
        self.btn_robot_home.state(["disabled"])
        self.btn_robot_classifier.state(["disabled"])
        self.btn_robot_sorter.state(["disabled"])
        self.btn_reset.state(["disabled"])
        self.classify_btn.state(["disabled"])

    def _enable_robot_actions(self):
        self.btn_robot_home.state(["!disabled"])
        self.btn_robot_classifier.state(["!disabled"])
        self.btn_robot_sorter.state(["!disabled"])
        self.btn_reset.state(["!disabled"])
        self.classify_btn.state(["!disabled"])

    def _start_log_poller(self):
        if self._log_poller_id is not None:
            return
        def _poll():
            try:
                while True:
                    kind, payload = self.log_queue.get_nowait()
                    if kind == "log":
                        self.log(payload)
                    elif kind == "done":
                        rc, name = payload
                        if rc == 0:
                            self.log(f"✅ {name} completed successfully.")
                            messagebox.showinfo(name, f"{name} completed successfully.")
                        else:
                            self.log(f"❌ {name} failed (exit code {rc}).")
                            messagebox.showerror(name, f"{name} failed (exit code {rc}).")
                        self._enable_robot_actions()
            except queue.Empty:
                pass
            self._log_poller_id = self.after(80, _poll)
        _poll()

    def _stop_log_poller(self):
        if self._log_poller_id is not None:
            try:
                self.after_cancel(self._log_poller_id)
            except Exception:
                pass
            self._log_poller_id = None

    def _run_external_script_async(self, script_path: str, friendly_name: str):
        """Launch script in a worker thread, stream stdout/stderr live, keep camera running."""
        self._disable_robot_actions()
        self.log(f"⚙️ {friendly_name} started ...")

        def _worker():
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-u", script_path],  # -u = unbuffered output
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1
                )

                def _read_pipe(pipe, tag):
                    for line in iter(pipe.readline, ''):
                        if line:
                            self.log_queue.put(("log", f"{tag}: {line.rstrip()}"))
                    pipe.close()

                t_out = threading.Thread(target=_read_pipe, args=(proc.stdout, "OUT"), daemon=True)
                t_err = threading.Thread(target=_read_pipe, args=(proc.stderr, "ERR"), daemon=True)
                t_out.start()
                t_err.start()

                rc = proc.wait()
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
                self.log_queue.put(("done", (rc, friendly_name)))

            except Exception as e:
                self.log_queue.put(("log", f"ERROR launching {friendly_name}: {e}"))
                self.log_queue.put(("done", (1, friendly_name)))

        threading.Thread(target=_worker, daemon=True).start()
        self._start_log_poller()

    # ---------- Robot actions (non-blocking) ----------
    def run_robot_home(self):
        self._run_external_script_async("Move_home.py", "Robot Home")

    def run_robot_classifier(self):
        self._run_external_script_async("Move_scan.py", "Robot Classifier")

    # ---------- Reset / Close ----------
    def reset_app(self):
        self.stop_stream()
        self.camera_combo.set("")
        self.camera_combo["values"] = []
        self.populate_cameras()
        self.model = None
        self.class_names = None
        self.model_path_var.set("")
        self.labels_path_var.set("")
        self.model_entry.configure(state="normal"); self.model_entry.delete(0, "end"); self.model_entry.configure(state="readonly")
        self.labels_entry.configure(state="normal"); self.labels_entry.delete(0, "end"); self.labels_entry.configure(state="readonly")
        self.result_box.configure(text="—", bg="#222", fg="#eee")
        self.status.delete("1.0", "end")
        self.log("Application reset.")
        self.autofocus_var.set(True)
        self.sld_focus.state(["disabled"])
        self.focus_val_lbl.configure(text="-")

    def on_close(self):
        self.stop_stream()
        self._stop_log_poller()
        self.destroy()

if __name__ == "__main__":
    np.set_printoptions(suppress=True)
    App().mainloop()