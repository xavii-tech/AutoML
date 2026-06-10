import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import threading
import sys
import os

# Video animation support
try:
    import imageio
    from PIL import Image, ImageTk
    VIDEO_SUPPORT = True
except ImportError:
    VIDEO_SUPPORT = False

from coret import run_basic_automl
from nprepro import label_encode_large_dataset


# =========================
# Theme tokens
# =========================
# Color tuples are (light_mode, dark_mode) so the whole UI reacts to the
# appearance-mode toggle in the sidebar.

ACCENT        = ("#2563EB", "#3B82F6")
ACCENT_HOVER  = ("#1D4ED8", "#2563EB")
SUCCESS       = ("#16A34A", "#22C55E")
SUCCESS_HOVER = ("#15803D", "#16A34A")
MUTED         = ("#6B7280", "#9CA3AF")
CARD          = ("#FFFFFF", "#23232E")
CARD_BORDER   = ("#E5E7EB", "#34343F")
APP_BG        = ("#F3F4F6", "#17171F")
SIDEBAR_BG    = ("#FFFFFF", "#1B1B24")

FONT_FAMILY = "Segoe UI"
MONO_FAMILY = "Consolas"


# =========================
# Redirect terminal output
# =========================

class RedirectText:
    def __init__(self, widget):
        self.widget = widget

    def write(self, string):
        self.widget.insert("end", string)
        self.widget.see("end")

    def flush(self):
        pass


# =========================
# Main App
# =========================

class AutoMLApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("Light")
        ctk.set_default_color_theme("blue")

        self.title("AutoML Studio")
        self.geometry("1200x860")
        self.minsize(1040, 720)
        self.configure(fg_color=APP_BG)

        # shared variables
        self.selected_file    = tk.StringVar()
        self.problem_type_var = ctk.StringVar(value="Regression")
        self.cpu_var          = tk.IntVar(value=75)
        self.outlier_option        = ctk.StringVar(value="None")
        self.outlier_contamination = ctk.StringVar(value="0.05")
        self.skip_preprocess  = tk.BooleanVar()
        self.dark_mode        = tk.BooleanVar(value=False)

        self.column_vars      = {}
        self.df               = None
        self.selected_targets = []

        # set after preprocessing finishes
        self.preprocessed_path = None

        # Video animation state
        self._video_frames   = []
        self._video_frame_idx = 0
        self._video_job      = None
        self._video_running  = False
        self._load_video_frames()

        self.build_layout()
        self._center_window(1200, 860)

        sys.stdout = RedirectText(self.terminal)

    # =========================
    # Small helpers
    # =========================

    def _center_window(self, w, h):
        self.update_idletasks()
        x = (self.winfo_screenwidth() - w) // 2
        y = (self.winfo_screenheight() - h) // 2
        self.geometry(f"{w}x{h}+{max(0, x)}+{max(0, y)}")

    def _font(self, size=13, weight="normal"):
        return ctk.CTkFont(family=FONT_FAMILY, size=size, weight=weight)

    def _mono(self, size=12):
        return ctk.CTkFont(family=MONO_FAMILY, size=size)

    def _card(self, parent, **kwargs):
        opts = dict(
            corner_radius=14,
            fg_color=CARD,
            border_width=1,
            border_color=CARD_BORDER,
        )
        opts.update(kwargs)
        return ctk.CTkFrame(parent, **opts)

    def _section_title(self, parent, text, icon=""):
        label_text = f"{icon}  {text}" if icon else text
        return ctk.CTkLabel(
            parent, text=label_text,
            font=self._font(16, "bold"),
            anchor="w",
        )

    # =========================
    # Video loader
    # =========================

    def _load_video_frames(self):
        """Load all PNG frames from the automl_frames/ folder."""
        if not VIDEO_SUPPORT:
            return
        script_dir   = os.path.dirname(os.path.abspath(__file__))
        frames_dir   = os.path.join(script_dir, "automl_frames")
        self._video_fps = 30  # original video fps

        if not os.path.isdir(frames_dir):
            print(f"[Video] Frames folder not found: {frames_dir}")
            return
        try:
            frame_files = sorted(
                f for f in os.listdir(frames_dir) if f.endswith(".png")
            )
            for fname in frame_files:
                img = Image.open(os.path.join(frames_dir, fname)) \
                           .resize((300, 140), Image.LANCZOS).convert("RGB")

                import numpy as np
                arr = np.array(img, dtype=np.float32)

                # Sample background color from the 4 corners (avg)
                corners = [
                    arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]
                ]
                bg_color = np.mean(corners, axis=0)  # e.g. near-black or grey

                # Replace pixels similar to bg_color (within tolerance 40)
                diff = np.abs(arr - bg_color)
                mask = np.all(diff < 40, axis=2)
                arr[mask] = [255, 255, 255]

                final = Image.fromarray(arr.astype(np.uint8), "RGB")
                self._video_frames.append(ImageTk.PhotoImage(final))
            print(f"[Video] Loaded {len(self._video_frames)} frames from automl_frames/")
        except Exception as e:
            print(f"[Video] Could not load frames: {e}")

    # =========================
    # Layout skeleton
    # =========================

    def build_layout(self):

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()

        # ---- main area ----
        self.main = ctk.CTkFrame(self, fg_color="transparent")
        self.main.grid(row=0, column=1, sticky="nsew", padx=(0, 6), pady=6)
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(0, weight=0)   # dataset row
        self.main.grid_rowconfigure(1, weight=1)   # page content
        self.main.grid_rowconfigure(2, weight=0)   # terminal

        self._build_dataset_row()

        self.page_preprocess = ctk.CTkFrame(self.main, fg_color="transparent")
        self.page_automl     = ctk.CTkFrame(self.main, fg_color="transparent")

        self._build_preprocess_page()
        self._build_automl_page()

        self._build_terminal()

        self.show_preprocess()
        self._apply_listbox_theme()

    # =========================
    # Sidebar
    # =========================

    def _build_sidebar(self):
        sidebar = ctk.CTkFrame(self, width=240, corner_radius=0, fg_color=SIDEBAR_BG)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.grid_propagate(False)
        sidebar.grid_rowconfigure(4, weight=1)   # spacer pushes footer down

        # ---- brand ----
        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.grid(row=0, column=0, sticky="ew", padx=20, pady=(26, 8))
        ctk.CTkLabel(
            brand, text="◆  AutoML Studio",
            font=self._font(20, "bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            brand, text="Train models, no code required",
            font=self._font(11), text_color=MUTED,
        ).pack(anchor="w", pady=(2, 0))

        # ---- nav ----
        nav = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav.grid(row=1, column=0, sticky="ew", padx=14, pady=(18, 0))

        self.btn_preprocess = ctk.CTkButton(
            nav, text="🧹   Preprocessing",
            anchor="w", height=42, corner_radius=10,
            font=self._font(14, "bold"),
            command=self.show_preprocess,
        )
        self.btn_preprocess.pack(fill="x", pady=6)

        self.btn_automl = ctk.CTkButton(
            nav, text="🤖   Run AutoML",
            anchor="w", height=42, corner_radius=10,
            font=self._font(14, "bold"),
            command=self.show_automl,
        )
        self.btn_automl.pack(fill="x", pady=2)

        # ---- status pill ----
        self.status_pill = self._card(sidebar, corner_radius=10)
        self.status_pill.grid(row=2, column=0, sticky="ew", padx=18, pady=(22, 0))
        inner = ctk.CTkFrame(self.status_pill, fg_color="transparent")
        inner.pack(fill="x", padx=12, pady=10)
        self.status_dot = ctk.CTkLabel(
            inner, text="●", text_color=MUTED, font=self._font(14, "bold"), width=14
        )
        self.status_dot.pack(side="left")
        self.status_label = ctk.CTkLabel(
            inner, text="Preprocessing Mode",
            font=self._font(12, "bold"), anchor="w",
        )
        self.status_label.pack(side="left", padx=(6, 0))

        # ---- footer: theme toggle + version ----
        footer = ctk.CTkFrame(sidebar, fg_color="transparent")
        footer.grid(row=5, column=0, sticky="ew", padx=20, pady=20)
        self.theme_switch = ctk.CTkSwitch(
            footer, text="Dark mode",
            variable=self.dark_mode, command=self._toggle_theme,
            font=self._font(12),
        )
        self.theme_switch.pack(anchor="w")
        ctk.CTkLabel(
            footer, text="v1.0", font=self._font(10), text_color=MUTED,
        ).pack(anchor="w", pady=(10, 0))

    def _toggle_theme(self):
        ctk.set_appearance_mode("Dark" if self.dark_mode.get() else "Light")
        self._apply_listbox_theme()

    def _apply_listbox_theme(self):
        """Recolor the raw tk.Listbox / tk.Label to match the active CTk theme."""
        if ctk.get_appearance_mode() == "Dark":
            bg, fg, sel, hl, vid_bg = "#2B2B36", "#E5E7EB", "#3B82F6", "#3A3A47", "#23232E"
        else:
            bg, fg, sel, hl, vid_bg = "#FFFFFF", "#1F2937", "#2563EB", "#D1D5DB", "#FFFFFF"
        if hasattr(self, "target_listbox"):
            self.target_listbox.configure(
                bg=bg, fg=fg, selectbackground=sel,
                selectforeground="white", highlightbackground=hl,
            )
        if hasattr(self, "video_label"):
            self.video_label.configure(bg=vid_bg)

    def _set_busy(self, busy, message=None):
        """Toggle the status dot color + indeterminate progress bars."""
        if busy:
            self.status_dot.configure(text_color=("#D97706", "#F59E0B"))  # amber
            if message:
                self.status_label.configure(text=message)
            for bar in (self.preprocess_progress, self.automl_progress):
                bar.grid()
                bar.configure(mode="indeterminate")
                bar.start()
        else:
            self.status_dot.configure(text_color=SUCCESS)
            self.status_label.configure(text=getattr(self, "_mode_text", "Ready"))
            for bar in (self.preprocess_progress, self.automl_progress):
                bar.stop()
                bar.grid_remove()

    # =========================
    # Shared dataset row
    # =========================

    def _build_dataset_row(self):

        f = self._card(self.main)
        f.grid(row=0, column=0, sticky="ew", padx=14, pady=(8, 6))
        f.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(f, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=16, pady=(12, 0))
        self._section_title(header, "Dataset", icon="📂").pack(side="left")
        self.dataset_info_label = ctk.CTkLabel(
            header, text="No dataset loaded",
            font=self._font(12), text_color=MUTED,
        )
        self.dataset_info_label.pack(side="right")

        self.dataset_entry = ctk.CTkEntry(
            f, textvariable=self.selected_file, height=38,
            placeholder_text="Select a .csv file to get started…",
        )
        self.dataset_entry.grid(row=1, column=0, sticky="ew", padx=(16, 8), pady=(8, 14))

        ctk.CTkButton(
            f, text="Browse", width=120, height=38, corner_radius=10,
            font=self._font(13, "bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self.browse_file,
        ).grid(row=1, column=1, padx=(0, 16), pady=(8, 14))

    # =========================
    # Shared terminal  (taller)
    # =========================

    def _build_terminal(self):

        f = self._card(self.main)
        f.grid(row=2, column=0, sticky="ew", padx=14, pady=(6, 8))

        self._section_title(f, "Terminal", icon="🖥").pack(
            anchor="w", padx=16, pady=(12, 0))

        # height increased to 220
        self.terminal = ctk.CTkTextbox(
            f, height=220, corner_radius=10, font=self._mono(12),
            fg_color=("#F8FAFC", "#1A1A22"),
        )
        self.terminal.pack(fill="both", expand=True, padx=14, pady=(8, 14))

    # =========================
    # PAGE 1 — Preprocessing
    # =========================

    def _build_preprocess_page(self):

        p = self.page_preprocess
        p.grid_columnconfigure(0, weight=5)   # preprocessing options — much wider
        p.grid_columnconfigure(1, weight=2)   # preprocessing log
        p.grid_rowconfigure(0, weight=1)

        # ============================================================
        # LEFT PANEL — fixed layout: scrollable middle, pinned button
        # ============================================================
        left_outer = self._card(p)
        left_outer.grid(row=0, column=0, sticky="nsew", padx=(14, 7), pady=8)
        left_outer.grid_columnconfigure(0, weight=1)
        left_outer.grid_rowconfigure(0, weight=0)   # title
        left_outer.grid_rowconfigure(1, weight=1)   # scrollable content
        left_outer.grid_rowconfigure(2, weight=0)   # progress
        left_outer.grid_rowconfigure(3, weight=0)   # button — always pinned

        # Title
        self._section_title(left_outer, "Preprocessing Options", icon="⚙").grid(
            row=0, column=0, pady=(14, 6), padx=16, sticky="w")

        # Scrollable content area — all options live here
        scroll = ctk.CTkScrollableFrame(left_outer, label_text="", fg_color="transparent")
        scroll.grid(row=1, column=0, sticky="nsew", padx=10, pady=0)
        scroll.grid_columnconfigure(1, weight=1)

        # ── Target Columns ──────────────────────────────────────────
        tgt_header = ctk.CTkFrame(scroll, fg_color="transparent")
        tgt_header.grid(row=0, column=0, columnspan=2, padx=8, pady=(8, 2), sticky="ew")
        ctk.CTkLabel(tgt_header, text="Target Columns",
                     font=self._font(13, "bold")).pack(side="left")
        ctk.CTkButton(
            tgt_header, text="Clear", width=58, height=26, corner_radius=8,
            fg_color="transparent", border_width=1, border_color=CARD_BORDER,
            text_color=MUTED, hover_color=("#F1F5F9", "#2A2A35"),
            font=self._font(11), command=self._clear_targets,
        ).pack(side="right", padx=(6, 0))
        ctk.CTkButton(
            tgt_header, text="Select all", width=78, height=26, corner_radius=8,
            fg_color="transparent", border_width=1, border_color=CARD_BORDER,
            text_color=MUTED, hover_color=("#F1F5F9", "#2A2A35"),
            font=self._font(11), command=self._select_all_targets,
        ).pack(side="right")

        self.target_listbox = tk.Listbox(
            scroll,
            selectmode=tk.MULTIPLE,
            height=9,
            relief="flat",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#cccccc",
            selectbackground="#2563EB",
            selectforeground="white",
            activestyle="none",
            font=(FONT_FAMILY, 11),
        )
        self.target_listbox.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8, pady=(2, 10))

        # ── Problem Type ─────────────────────────────────────────────
        ctk.CTkLabel(scroll, text="Problem Type", font=self._font(13)).grid(
            row=2, column=0, padx=8, sticky="w", pady=4)
        ctk.CTkOptionMenu(
            scroll, variable=self.problem_type_var,
            values=["Regression", "Classification"],
            fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER,
        ).grid(row=2, column=1, padx=8, sticky="ew", pady=4)

        # ── Outlier Handling ─────────────────────────────────────────
        ctk.CTkLabel(scroll, text="Outlier Handling", font=self._font(13)).grid(
            row=3, column=0, padx=8, sticky="w", pady=4)
        ctk.CTkOptionMenu(
            scroll, variable=self.outlier_option,
            values=["None", "IQR", "ZScore", "Isolation Forest"],
            fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER,
        ).grid(row=3, column=1, padx=8, sticky="ew", pady=4)

        # ── Contamination (shown only when Isolation Forest is selected) ──
        self._cont_label = ctk.CTkLabel(scroll, text="Contamination (0–0.5)", font=self._font(13))
        self._cont_entry = ctk.CTkEntry(scroll, textvariable=self.outlier_contamination, width=80)

        def _toggle_contamination(*_):
            if self.outlier_option.get() == "Isolation Forest":
                self._cont_label.grid(row=4, column=0, padx=8, sticky="w")
                self._cont_entry.grid(row=4, column=1, padx=8, sticky="ew", pady=2)
            else:
                self._cont_label.grid_remove()
                self._cont_entry.grid_remove()

        self.outlier_option.trace_add("write", _toggle_contamination)

        # ── Skip Preprocessing ───────────────────────────────────────
        ctk.CTkCheckBox(
            scroll, text="Skip Preprocessing",
            variable=self.skip_preprocess, font=self._font(13),
        ).grid(row=5, column=0, columnspan=2, padx=8, pady=10, sticky="w")

        # ── Ignore Columns ───────────────────────────────────────────
        ctk.CTkLabel(scroll, text="Ignore Columns",
                     font=self._font(13, "bold")).grid(
            row=6, column=0, columnspan=2, padx=8, pady=(8, 2), sticky="w")

        # inner scrollable frame for column checkboxes
        self.columns_frame = ctk.CTkScrollableFrame(scroll, height=150, fg_color=("#F8FAFC", "#1A1A22"))
        self.columns_frame.grid(row=7, column=0, columnspan=2, padx=8, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(self.columns_frame,
                     text="Load a dataset to see columns",
                     text_color=MUTED).pack(anchor="w", padx=4)

        # ── Progress bar (indeterminate while running) ──
        self.preprocess_progress = ctk.CTkProgressBar(left_outer, height=6, corner_radius=3)
        self.preprocess_progress.grid(row=2, column=0, padx=16, pady=(0, 4), sticky="ew")
        self.preprocess_progress.grid_remove()

        # ── Run Preprocessing button — PINNED at bottom, never hidden ──
        self.run_preprocess_btn = ctk.CTkButton(
            left_outer,
            text="▶   Run Preprocessing",
            height=46, corner_radius=12,
            font=self._font(15, "bold"),
            fg_color=SUCCESS,
            hover_color=SUCCESS_HOVER,
            command=self.start_preprocessing
        )
        self.run_preprocess_btn.grid(row=3, column=0, padx=16, pady=(6, 16), sticky="ew")

        # ============================================================
        # RIGHT PANEL — log
        # ============================================================
        right = self._card(p)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 14), pady=8)

        self._section_title(right, "Preprocessing Log", icon="📝").pack(
            anchor="w", padx=16, pady=(14, 4))

        self.preprocess_log = ctk.CTkTextbox(
            right, corner_radius=10, font=self._mono(12),
            fg_color=("#F8FAFC", "#1A1A22"),
        )
        self.preprocess_log.pack(fill="both", expand=True, padx=14, pady=(4, 14))
        self.preprocess_log.insert("1.0", "Preprocessing output will appear here...\n")

    def _select_all_targets(self):
        self.target_listbox.select_set(0, tk.END)

    def _clear_targets(self):
        self.target_listbox.selection_clear(0, tk.END)

    # =========================
    # PAGE 2 — Run AutoML
    # =========================

    def _build_automl_page(self):

        p = self.page_automl
        p.grid_columnconfigure(0, weight=3)   # settings — wider
        p.grid_columnconfigure(1, weight=2)   # results — narrower
        p.grid_rowconfigure(0, weight=1)

        # ---- left: settings ----
        settings = self._card(p)
        settings.grid(row=0, column=0, sticky="nsew", padx=(14, 7), pady=8)
        settings.grid_columnconfigure(1, weight=1)

        self._section_title(settings, "AutoML Settings", icon="🤖").grid(
            row=0, column=0, columnspan=2, padx=16, pady=(14, 12), sticky="w")

        # ── Target verification (read-only badge, no listbox) ──
        ctk.CTkLabel(settings, text="Target Columns", font=self._font(13)).grid(
            row=1, column=0, padx=16, sticky="w")
        self.target_verify_label = ctk.CTkLabel(
            settings,
            text="—",
            fg_color=("#EAF4FF", "#1E2A3A"),
            corner_radius=8,
            wraplength=300,
            justify="left",
            anchor="w",
            font=self._font(12),
            padx=10, pady=8
        )
        self.target_verify_label.grid(row=1, column=1, padx=16, pady=6, sticky="ew")

        # ── Problem type ──
        ctk.CTkLabel(settings, text="Problem Type", font=self._font(13)).grid(
            row=2, column=0, padx=16, sticky="w")
        ctk.CTkOptionMenu(
            settings, variable=self.problem_type_var,
            values=["Regression", "Classification"],
            fg_color=ACCENT, button_color=ACCENT_HOVER, button_hover_color=ACCENT_HOVER,
        ).grid(row=2, column=1, padx=16, sticky="ew", pady=8)

        # ── CPU slider with live % label ──
        ctk.CTkLabel(settings, text="CPU Usage", font=self._font(13)).grid(
            row=3, column=0, padx=16, sticky="w")

        cpu_row = ctk.CTkFrame(settings, fg_color="transparent")
        cpu_row.grid(row=3, column=1, sticky="ew", padx=16, pady=8)
        cpu_row.grid_columnconfigure(0, weight=1)

        self.cpu_slider = ctk.CTkSlider(
            cpu_row, from_=10, to=100, variable=self.cpu_var,
            button_color=ACCENT, button_hover_color=ACCENT_HOVER, progress_color=ACCENT,
        )
        self.cpu_slider.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.cpu_pct_label = ctk.CTkLabel(
            cpu_row, text=f"{self.cpu_var.get()}%",
            width=46, anchor="e",
            font=self._font(13, "bold")
        )
        self.cpu_pct_label.grid(row=0, column=1)

        # update label whenever slider moves
        self.cpu_var.trace_add("write", lambda *_: self.cpu_pct_label.configure(
            text=f"{int(self.cpu_var.get())}%"
        ))

        # ── Progress bar (indeterminate while running) ──
        self.automl_progress = ctk.CTkProgressBar(settings, height=6, corner_radius=3)
        self.automl_progress.grid(row=4, column=0, columnspan=2, padx=16, pady=(14, 0), sticky="ew")
        self.automl_progress.grid_remove()

        # ── Run AutoML button ──
        self.run_automl_btn = ctk.CTkButton(
            settings,
            text="▶   Run AutoML",
            height=46, corner_radius=12,
            font=self._font(15, "bold"),
            fg_color=ACCENT, hover_color=ACCENT_HOVER,
            command=self.start_automl
        )
        self.run_automl_btn.grid(row=5, column=0, columnspan=2, padx=16, pady=(10, 18), sticky="ew")

        # ── Video animation label (hidden until AutoML runs) ──
        self.video_label = tk.Label(
            settings,
            bg="#FFFFFF",
            bd=0,
            highlightthickness=0
        )
        # row=6, hidden by default — shown when animation starts

        # ---- right: results ----
        results = self._card(p)
        results.grid(row=0, column=1, sticky="nsew", padx=(7, 14), pady=8)

        self._section_title(results, "Results", icon="🏆").pack(
            anchor="w", padx=16, pady=(14, 4))

        self.results_box = ctk.CTkTextbox(
            results, corner_radius=10, font=self._mono(12),
            fg_color=("#F8FAFC", "#1A1A22"),
        )
        self.results_box.pack(fill="both", expand=True, padx=14, pady=(4, 14))
        self.results_box.insert("1.0", "AutoML results will appear here...\n")

    # =========================
    # Sidebar navigation
    # =========================

    def show_preprocess(self):
        self.page_automl.grid_remove()
        self.page_preprocess.grid(row=1, column=0, sticky="nsew", padx=0)
        self._mode_text = "Preprocessing Mode"
        self.status_label.configure(text=self._mode_text)
        self._highlight_btn(self.btn_preprocess)
        self.terminal.configure(height=80)   # smaller terminal for preprocessing

    def show_automl(self):
        self.page_preprocess.grid_remove()
        self.page_automl.grid(row=1, column=0, sticky="nsew", padx=0)
        self._mode_text = "Run AutoML Mode"
        self.status_label.configure(text=self._mode_text)
        self._highlight_btn(self.btn_automl)
        self._update_target_verify()
        self.terminal.configure(height=220)  # restore full terminal for automl

    def _highlight_btn(self, active_btn):
        for btn in (self.btn_preprocess, self.btn_automl):
            if btn is active_btn:
                btn.configure(
                    fg_color=ACCENT, hover_color=ACCENT_HOVER, text_color="#FFFFFF"
                )
            else:
                btn.configure(
                    fg_color="transparent",
                    hover_color=("#EEF2FF", "#262633"),
                    text_color=("#374151", "#D1D5DB"),
                )

    def _update_target_verify(self):
        """Show confirmed targets as a green badge on the AutoML page."""
        if self.selected_targets:
            txt = "  ✅  " + ",  ".join(self.selected_targets)
            self.target_verify_label.configure(text=txt, fg_color=("#DFF6E4", "#163024"))
        else:
            self.target_verify_label.configure(
                text="  ⚠  No targets selected — run Preprocessing first",
                fg_color=("#FFF3CD", "#3A3320")
            )

    # =========================
    # Load dataset
    # =========================

    def browse_file(self):

        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path:
            return

        self.selected_file.set(path)

        try:
            self.df = pd.read_csv(path)

            self.target_listbox.delete(0, tk.END)
            for col in self.df.columns:
                self.target_listbox.insert(tk.END, col)

            for widget in self.columns_frame.winfo_children():
                widget.destroy()
            self.column_vars.clear()
            for col in self.df.columns:
                var = tk.BooleanVar()
                self.column_vars[col] = var
                ctk.CTkCheckBox(
                    self.columns_frame, text=col, variable=var
                ).pack(anchor="w", padx=4, pady=1)

            rows, cols = self.df.shape
            self.dataset_info_label.configure(
                text=f"📄 {os.path.basename(path)}   •   {rows:,} rows × {cols} cols",
                text_color=SUCCESS,
            )

            print(f"Loaded dataset: {path}")
            print(f"Shape: {self.df.shape}")

        except Exception as e:
            self.dataset_info_label.configure(text="Failed to load dataset", text_color=MUTED)
            messagebox.showerror("Error", str(e))

    # =========================
    # Preprocessing pipeline
    # =========================

    def start_preprocessing(self):

        if not self.selected_file.get():
            messagebox.showerror("Error", "Please select a dataset first.")
            return

        indices = self.target_listbox.curselection()
        if not indices:
            messagebox.showerror("Error", "Please select at least one target column.")
            return

        self.selected_targets = [self.target_listbox.get(i) for i in indices]
        self.run_preprocess_btn.configure(state="disabled", text="Running...")
        self._set_busy(True, "Preprocessing…")
        threading.Thread(target=self._run_preprocessing, daemon=True).start()

    def _run_preprocessing(self):

        def log(msg):
            self.preprocess_log.insert("end", msg + "\n")
            self.preprocess_log.see("end")

        try:
            log("\n--- Starting Preprocessing ---\n")
            print("\nStarting Preprocessing...\n")

            df = pd.read_csv(self.selected_file.get())

            drop_cols = [c for c, v in self.column_vars.items() if v.get()]
            if drop_cols:
                df.drop(columns=drop_cols, inplace=True)
                log(f"Dropped columns: {drop_cols}")
                print(f"Dropping columns: {drop_cols}")

            temp_file = "temp_after_drop.csv"
            df.to_csv(temp_file, index=False)

            if self.skip_preprocess.get():
                self.preprocessed_path = temp_file
                log("Preprocessing skipped. Raw file will be used for AutoML.")
                print("Skipping preprocessing.")
            else:
                output_file = "preprocessed_dataset.csv"
                # Map UI labels → nprepro method keys
                _method_map = {
                    "None": "none",
                    "IQR": "iqr",
                    "ZScore": "zscore",
                    "Isolation Forest": "isolation_forest",
                }
                _method  = _method_map.get(self.outlier_option.get(), "none")
                try:
                    _contam = float(self.outlier_contamination.get())
                    _contam = max(0.001, min(0.5, _contam))   # clamp to valid range
                except ValueError:
                    _contam = 0.05

                label_encode_large_dataset(
                    input_csv=temp_file,
                    target_columns=self.selected_targets,
                    output_csv=output_file,
                    outlier_method=_method,
                    outlier_contamination=_contam,
                    problem_type=self.problem_type_var.get()
                )
                self.preprocessed_path = output_file
                log(f"\n✅ Preprocessing complete → {output_file}")

            log("\n🔀 Redirecting to Run AutoML page...")
            self.after(800, self.show_automl)

        except Exception as e:
            log(f"\n❌ Error: {e}")
            print(f"Preprocessing error: {e}")

        finally:
            self.run_preprocess_btn.configure(state="normal", text="▶   Run Preprocessing")
            self.after(0, lambda: self._set_busy(False))

    # =========================
    # Video animation helpers
    # =========================

    def _start_animation(self):
        """Show the video label and begin looping frames."""
        if not self._video_frames:
            return
        self._video_running  = True
        self._video_frame_idx = 0
        # Place the label below the Run AutoML button (row 6)
        self.video_label.grid(
            in_=self.run_automl_btn.master,
            row=6, column=0, columnspan=2,
            padx=16, pady=(0, 14), sticky="ew"
        )
        self._tick_animation()

    def _tick_animation(self):
        if not self._video_running:
            return
        frame = self._video_frames[self._video_frame_idx]
        self.video_label.configure(image=frame)
        self.video_label.image = frame          # keep reference
        self._video_frame_idx = (self._video_frame_idx + 1) % len(self._video_frames)
        delay = int(1000 / getattr(self, "_video_fps", 30))
        self._video_job = self.after(delay, self._tick_animation)

    def _stop_animation(self):
        """Stop the animation and hide the label."""
        self._video_running = False
        if self._video_job:
            self.after_cancel(self._video_job)
            self._video_job = None
        self.video_label.grid_remove()

    # =========================
    # AutoML pipeline
    # =========================

    def start_automl(self):

        if not self.preprocessed_path:
            messagebox.showerror("Error", "Please run Preprocessing first.")
            return

        if not self.selected_targets:
            messagebox.showerror("Error", "No target columns found. Please run Preprocessing first.")
            return

        self.automl_input = self.preprocessed_path
        self.run_automl_btn.configure(state="disabled", text="Running...")
        self._set_busy(True, "Running AutoML…")
        self._start_animation()
        threading.Thread(target=self._run_automl, daemon=True).start()

    def _run_automl(self):

        def log(msg):
            self.results_box.insert("end", msg + "\n")
            self.results_box.see("end")

        try:
            self.results_box.delete("1.0", "end")
            log("--- AutoML Started ---")
            log(f"Input  : {self.automl_input}")
            log(f"Target : {self.selected_targets}")
            log(f"Type   : {self.problem_type_var.get()}\n")
            print(f"\nRunning AutoML on: {self.automl_input}\n")

            results = run_basic_automl(
                self.automl_input,
                self.selected_targets,
                self.problem_type_var.get(),
                self.cpu_var.get()
            )

            best_model, all_results, _, _, mae, rmse, r2, *_ = results

            log("\n========== RESULTS ==========\n")
            for name, score in all_results:
                log(f"  {name:<30} {round(score, 4)}")

            log(f"\n🏆 Best Model : {best_model[0]}")

            if self.problem_type_var.get() == "Regression":
                log(f"   MAE   : {mae, 4}")
                log(f"   RMSE  : {rmse, 4}")
                log(f"   R²    : {r2, 4}")

            print("\n========== RESULTS ==========")
            for name, score in all_results:
                print(f"{name:<25} {score}")
            print(f"\nBest Model: {best_model[0]}")
            if self.problem_type_var.get() == "Regression":
                print(f"MAE: {mae}  RMSE: {rmse}  R²: {r2}")

        except Exception as e:
            log(f"\n❌ Error: {e}")
            print(f"AutoML error: {e}")

        finally:
            self.run_automl_btn.configure(state="normal", text="▶   Run AutoML")
            self.after(0, self._stop_animation)
            self.after(0, lambda: self._set_busy(False))


# =========================

if __name__ == "__main__":
    app = AutoMLApp()
    app.mainloop()
