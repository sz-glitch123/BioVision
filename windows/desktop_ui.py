"""BioVision modern desktop GUI, 64x64 drawing and native Windows image drops."""

import ctypes
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps, ImageTk
import torch
from species_catalog import CatalogWindow

ROOT = Path(__file__).resolve().parent
GRID = 64
SCALE = 7
DISPLAY = GRID * SCALE

BG = "#edf3f6"
PAPER = "#ffffff"
INK = "#152c3a"
MUTED = "#5e7480"
SOFT = "#90a4ae"
TEAL = "#087e83"
TEAL_DARK = "#08696d"
TEAL_PALE = "#e6f4f4"
LINE = "#d5e2e8"
DARK = "#172a36"
FONTS = ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI")
FONT = FONTS[0]
BROAD_MODES = ("broad", "plant_broad")
PHOTO_MODES = ("species", "plant", *BROAD_MODES)
FORMAT_FILTER = [
    ("图片文件", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff *.gif"),
    ("所有文件", "*.*"),
]
MODES = (
    ("species", "精细动物", "物种分类"),
    ("plant", "精细植物", "物种分类"),
    ("broad", "动物候选", "广谱检索"),
    ("plant_broad", "植物候选", "广谱检索"),
    ("sketch", "手绘动物", "简笔画"),
)


def contain_center(im, size, fill=0, max_content=None):
    max_content = max_content if max_content is not None else size
    fitted = ImageOps.contain(im, (max_content, max_content), Image.Resampling.LANCZOS)
    out = Image.new(im.mode, (size, size), fill)
    out.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    return out


def ink_bbox(im):
    return im.convert("L").point(lambda p: 255 if p > 40 else 0).getbbox()


def normalize_imported_ink(im):
    rgba = ImageOps.exif_transpose(im).convert("RGBA")
    bg = Image.new("RGBA", rgba.size, "white")
    bg.alpha_composite(rgba)
    gray = bg.convert("L")
    small = gray.resize((32, 32))
    border = sorted(
        [small.getpixel((x, y)) for x in range(32) for y in (0, 31)]
        + [small.getpixel((x, y)) for x in (0, 31) for y in range(1, 31)]
    )
    if border[len(border) // 2] > 127:
        gray = ImageOps.invert(gray)
    bbox = ink_bbox(gray)
    if bbox is None:
        return Image.new("L", (GRID, GRID), 0)
    return contain_center(gray.crop(bbox), GRID, 0, GRID - 6)


class NativeFileDrop:
    """Use shell32 WM_DROPFILES, requiring no external Tk extension or DLL."""

    WM_DROPFILES = 0x0233
    GWLP_WNDPROC = -4
    WM_NCDESTROY = 0x0082

    def __init__(self, root, widgets, on_files):
        self.root = root
        self.on_files = on_files
        self.accepted = []
        self.paths = []
        self.timer = None
        self.closed = False
        self.available = False
        if sys.platform != "win32":
            return
        from ctypes import wintypes

        self.shell = ctypes.WinDLL("shell32", use_last_error=True)
        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.wndproc_type = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t
        )
        self.setproc = getattr(self.user, "SetWindowLongPtrW", self.user.SetWindowLongW)
        self.setproc.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        self.setproc.restype = ctypes.c_void_p
        self.getproc = getattr(self.user, "GetWindowLongPtrW", self.user.GetWindowLongW)
        self.getproc.argtypes = [wintypes.HWND, ctypes.c_int]
        self.getproc.restype = ctypes.c_void_p
        self.callproc = self.user.CallWindowProcW
        self.callproc.argtypes = [
            ctypes.c_void_p,
            wintypes.HWND,
            wintypes.UINT,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        ]
        self.callproc.restype = ctypes.c_ssize_t
        self.user.GetParent.argtypes = [wintypes.HWND]
        self.user.GetParent.restype = wintypes.HWND
        self.user.IsWindow.argtypes = [wintypes.HWND]
        self.user.IsWindow.restype = wintypes.BOOL
        self.shell.DragAcceptFiles.argtypes = [wintypes.HWND, wintypes.BOOL]
        self.shell.DragAcceptFiles.restype = None
        self.shell.DragQueryFileW.argtypes = [
            ctypes.c_void_p,
            wintypes.UINT,
            wintypes.LPWSTR,
            wintypes.UINT,
        ]
        self.shell.DragQueryFileW.restype = wintypes.UINT
        self.shell.DragFinish.argtypes = [ctypes.c_void_p]
        self.shell.DragFinish.restype = None
        root.update_idletasks()
        # Real top-level HWND and actual input canvas; register the card and
        # intermediate widgets so hovering over its margins also accepts files.
        handles = [int(w.winfo_id()) for w in widgets]
        wrap = self.user.GetParent(root.winfo_id())
        if wrap:
            handles.insert(0, int(wrap))
        handles.append(int(root.winfo_id()))
        for hwnd in dict.fromkeys(handles):
            self.register(hwnd)
        self.available = bool(self.accepted)
        if self.available:
            self.timer = root.after(80, self.poll)
            root.bind("<Destroy>", self.on_destroy, add="+")

    def register(self, hwnd):
        previous = self.getproc(hwnd, self.GWLP_WNDPROC)
        if previous is None:
            return
        drop = self

        def wndproc(h, msg, wp, lp):
            if msg == drop.WM_DROPFILES:
                try:
                    count = drop.shell.DragQueryFileW(wp, 0xFFFFFFFF, None, 0)
                    files = []
                    for i in range(count):
                        n = drop.shell.DragQueryFileW(wp, i, None, 0)
                        buf = ctypes.create_unicode_buffer(n + 1)
                        drop.shell.DragQueryFileW(wp, i, buf, n + 1)
                        files.append(buf.value)
                    if files:
                        drop.paths.append(files)
                except Exception:
                    pass
                finally:
                    drop.shell.DragFinish(wp)
                return 0
            # Forward every unrelated message to the saved Tk window procedure.
            return drop.callproc(previous, h, msg, wp, lp)

        callback = self.wndproc_type(wndproc)
        replacement = ctypes.cast(callback, ctypes.c_void_p).value
        ctypes.set_last_error(0)
        old = self.setproc(hwnd, self.GWLP_WNDPROC, replacement)
        if old is None and ctypes.get_last_error():
            return
        self.accepted.append((hwnd, previous, replacement, callback))
        self.shell.DragAcceptFiles(hwnd, True)

    def poll(self):
        self.timer = None
        if self.closed:
            return
        if self.paths:
            files = self.paths.pop(0)
            self.on_files(files)
        if not self.closed:
            self.timer = self.root.after(80, self.poll)

    def on_destroy(self, event):
        if event.widget is self.root:
            self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.timer is not None:
            try:
                self.root.after_cancel(self.timer)
            except tk.TclError:
                pass
            self.timer = None
        # Retain callback objects even while the original window is destroying.
        # Restore only a hook still owned by this object.
        for hwnd, old, new, callback in self.accepted:
            if self.user.IsWindow(hwnd):
                self.shell.DragAcceptFiles(hwnd, False)
                if self.getproc(hwnd, self.GWLP_WNDPROC) == new:
                    self.setproc(hwnd, self.GWLP_WNDPROC, old)


class RecognitionApp:
    def __init__(self, window):
        self.window = window
        self.mode = tk.StringVar(value="species")
        self.grid_images = {"sketch": Image.new("L", (GRID, GRID), 0)}
        self.image_names = {"sketch": ""}
        self.photo_image = None
        self.photo_name = ""
        self.last_point = None
        self.tk_photo = None
        self.drop = None
        self.mode_buttons = {}
        self.mode_subtitles = {}
        window.title("动植物识别")
        window.geometry("1010x762")
        window.minsize(930, 752)
        window.configure(bg=BG)

        # Header: clear brand and offline status.
        header = tk.Frame(window, bg=DARK, height=72)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        mark = tk.Canvas(header, width=52, height=52, bg=DARK, highlightthickness=0)
        mark.pack(side=tk.LEFT, padx=(24, 13), pady=10)
        self.header_logo = None
        self.window_icon_loaded = False
        # Optional local artwork can be placed alongside this module in
        # PyInstaller's _internal directory. Keep a fallback for source tests.
        logo_png = ROOT / "BioVision_logo.png"
        logo_ico = ROOT / "BioVision.ico"
        if logo_png.is_file():
            try:
                with Image.open(logo_png) as source:
                    logo = ImageOps.contain(
                        source.convert("RGBA"), (52, 52), Image.Resampling.LANCZOS
                    )
                self.header_logo = ImageTk.PhotoImage(logo, master=window)
                mark.create_image(26, 26, image=self.header_logo, anchor=tk.CENTER)
            except (OSError, tk.TclError):
                self.header_logo = None
        if self.header_logo is None:
            mark.create_rectangle(2, 2, 50, 50, fill=TEAL, outline="")
            for x, y in [(13, 16), (23, 12), (34, 16), (42, 24)]:
                mark.create_oval(x - 4, y - 5, x + 4, y + 5, fill="#e4fcfe", outline="")
            mark.create_oval(13, 23, 39, 41, fill="#e4fcfe", outline="")
        if logo_ico.is_file() and sys.platform == "win32":
            try:
                window.iconbitmap(str(logo_ico))
                self.window_icon_loaded = True
            except tk.TclError:
                pass
        if not self.window_icon_loaded and self.header_logo is not None:
            try:
                window.iconphoto(True, self.header_logo)
                self.window_icon_loaded = True
            except tk.TclError:
                pass
        brand = tk.Frame(header, bg=DARK)
        brand.pack(side=tk.LEFT, fill=tk.Y, pady=7)
        tk.Label(
            brand,
            text="动植物识别",
            font=(FONT, 19, "bold"),
            bg=DARK,
            fg="white",
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            brand, text="BioVision", font=("Segoe UI", 10), bg=DARK, fg="#b8d1db", anchor="w"
        ).pack(anchor="w")
        badge = tk.Label(
            header,
            text="●  离线识别",
            font=(FONT, 11, "bold"),
            bg="#244452",
            fg="#a7f3db",
            padx=13,
            pady=8,
        )
        badge.pack(side=tk.RIGHT, padx=25, pady=10)
        self.catalog_button = self._button(
            header, "物种查询", self.open_catalog, "#087e83", "#08696d", "white"
        )
        self.catalog_button.pack(side=tk.RIGHT, padx=(0, 8), pady=10)
        self.catalog_window = None
        window.bind("<Control-f>", lambda e: self.open_catalog())

        # Mode switches: cards in a responsive row.
        modebar = tk.Frame(window, bg=BG)
        modebar.pack(fill=tk.X, padx=24, pady=(13, 9))
        for col, (mode, label, subtitle) in enumerate(MODES):
            modebar.grid_columnconfigure(col, weight=1, uniform="mode")
            tile = tk.Frame(modebar, bg=PAPER, highlightbackground=LINE, highlightthickness=1)
            tile.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 8, 0))
            b = tk.Label(
                tile,
                text=label,
                font=(FONT, 12, "bold"),
                bg=PAPER,
                fg=INK,
                cursor="hand2",
                pady=5,
                padx=9,
            )
            b.pack(fill=tk.X)
            sub = tk.Label(
                tile, text=subtitle, font=(FONT, 9), bg=PAPER, fg=MUTED, cursor="hand2", pady=3
            )
            sub.pack(fill=tk.X)
            self.mode_buttons[mode] = (tile, b, sub)
            for target in (tile, b, sub):
                target.bind("<Button-1>", lambda e, m=mode: self.select_mode(m))

        # Main workspace: one canvas shared by the five modes, result panel.
        self.footer = tk.Label(
            window,
            text="BioVision  /  本地运行 · 不上传图片   |   拖入图片自动识别   |   Ctrl+O 导入 · Ctrl+L 清空",
            font=(FONT, 9),
            bg=BG,
            fg=MUTED,
            anchor="w",
        )
        self.footer.pack(side=tk.BOTTOM, fill=tk.X, padx=25, pady=(0, 6))
        body = tk.Frame(window, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=24, pady=(0, 12))
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=1, minsize=300)
        body.grid_rowconfigure(0, weight=1)
        workspace = tk.Frame(body, bg=PAPER, highlightbackground=LINE, highlightthickness=1)
        workspace.grid(row=0, column=0, sticky="nsew", padx=(0, 13))
        workhead = tk.Frame(workspace, bg=PAPER)
        workhead.pack(fill=tk.X, padx=16, pady=(12, 5))
        self.workspace_title = tk.Label(
            workhead, text="识别输入", bg=PAPER, fg=INK, font=(FONT, 13, "bold"), anchor="w"
        )
        self.workspace_title.pack(side=tk.LEFT)
        self.input_tag = tk.Label(
            workhead,
            text="64 × 64",
            bg=TEAL_PALE,
            fg=TEAL_DARK,
            font=("Segoe UI", 10, "bold"),
            padx=8,
            pady=3,
        )
        self.input_tag.pack(side=tk.RIGHT)
        self.hint = tk.Label(
            workspace,
            bg=PAPER,
            fg=MUTED,
            font=(FONT, 9),
            anchor="w",
            justify=tk.LEFT,
            wraplength=500,
        )
        self.hint.pack(fill=tk.X, padx=16, pady=(0, 8))

        canvasframe = tk.Frame(workspace, bg="#203643", padx=4, pady=4)
        canvasframe.pack(padx=12)
        self.canvas = tk.Canvas(
            canvasframe,
            width=DISPLAY,
            height=DISPLAY,
            bg="#101a22",
            highlightthickness=0,
            borderwidth=0,
        )
        self.canvas.pack()
        self.canvas_item = self.canvas.create_image(0, 0, anchor=tk.NW)
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.drawing)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)
        self.input_filename = tk.Label(
            workspace,
            bg=PAPER,
            fg=MUTED,
            font=(FONT, 9),
            anchor="w",
            justify=tk.LEFT,
            wraplength=500,
        )
        self.input_filename.pack(fill=tk.X, padx=16, pady=(9, 5))

        panel = tk.Frame(body, bg=PAPER, highlightbackground=LINE, highlightthickness=1)
        panel.grid(row=0, column=1, sticky="nsew")
        tk.Label(
            panel, text="识别结果", bg=PAPER, fg=INK, font=(FONT, 14, "bold"), anchor="w"
        ).pack(fill=tk.X, padx=18, pady=(15, 8))
        self.status = tk.Label(
            panel,
            text="等待输入",
            bg=TEAL_PALE,
            fg=TEAL_DARK,
            font=(FONT, 10, "bold"),
            anchor="center",
            pady=5,
            padx=10,
        )
        self.status.pack(anchor="w", padx=18)
        self.result = tk.Label(
            panel,
            text="等待识别",
            font=(FONT, 15, "bold"),
            bg=PAPER,
            fg=INK,
            wraplength=290,
            justify=tk.LEFT,
            anchor="nw",
        )
        self.result.pack(fill=tk.X, padx=18, pady=(14, 6))
        self.result.bind(
            "<Configure>", lambda e: self.result.configure(wraplength=max(190, e.width - 4))
        )
        self.conf_text = tk.Label(
            panel, text="模型置信度  —", bg=PAPER, fg=MUTED, font=(FONT, 10), anchor="w"
        )
        self.conf_text.pack(fill=tk.X, padx=18, pady=(9, 5))
        self.conf_bar = tk.Canvas(panel, height=10, bg=PAPER, highlightthickness=0)
        self.conf_bar.pack(fill=tk.X, padx=18, pady=(0, 8))
        self.conf_value = None
        self.conf_bar.bind("<Configure>", self._paint_confidence)
        self.conf_help = tk.Label(
            panel,
            text="置信度是模型对本次预测的把握程度，不等同于实际准确率。",
            bg=PAPER,
            fg=MUTED,
            font=(FONT, 9),
            wraplength=290,
            justify=tk.LEFT,
            anchor="w",
        )
        self.conf_help.pack(fill=tk.X, padx=18, pady=(2, 13))
        tk.Frame(panel, bg=LINE, height=1).pack(fill=tk.X, padx=18)
        actions = tk.Frame(panel, bg=PAPER)
        actions.pack(fill=tk.X, padx=18, pady=(15, 10))
        self.predict_button = self._button(
            actions, "开始识别", self.predict, TEAL, TEAL_DARK, "white"
        )
        self.predict_button.pack(fill=tk.X, pady=(0, 8))
        self.import_button = self._button(
            actions, "导入图片", self.import_image, "#e6eef2", "#d9e7ed", INK
        )
        self.import_button.pack(fill=tk.X, pady=(0, 8))
        self.clear_button = self._button(
            actions, "清空画布", self.clear, PAPER, "#e6eef2", MUTED, bordered=True
        )
        self.clear_button.pack(fill=tk.X)

        usage = tk.Frame(panel, bg="#f3f7f9", highlightbackground=LINE, highlightthickness=1)
        self.usage = usage
        usage.pack(fill=tk.X, padx=18, pady=(10, 12))
        tk.Label(
            usage, text="快捷操作", bg="#f3f7f9", fg=INK, font=(FONT, 10, "bold"), anchor="w"
        ).pack(fill=tk.X, padx=11, pady=(9, 4))
        self.drop_hint = tk.Label(
            usage,
            text="拖入图片，自动识别\nCtrl+O 导入    Ctrl+L 清空",
            bg="#f3f7f9",
            fg=MUTED,
            font=(FONT, 9),
            wraplength=280,
            justify=tk.LEFT,
            anchor="w",
        )
        self.drop_hint.pack(fill=tk.X, padx=11, pady=(0, 9))
        window.bind("<Control-o>", lambda e: self.import_image())
        window.bind("<Control-l>", lambda e: self.clear())
        window.bind("<Control-Return>", lambda e: self.predict())

        self.change_mode()
        self.drop = NativeFileDrop(
            window,
            [
                workspace,
                workhead,
                self.workspace_title,
                self.input_tag,
                self.hint,
                canvasframe,
                self.canvas,
                self.input_filename,
            ],
            self._on_files_dropped,
        )
        if not self.drop.available:
            self.drop_hint.configure(text="使用「导入图片」选择文件\nCtrl+O 导入    Ctrl+L 清空")
            self.footer.configure(
                text="BioVision  /  本地运行 · 不上传图片   |   Ctrl+O 导入 · Ctrl+L 清空"
            )
        window.protocol("WM_DELETE_WINDOW", self.close)

    def open_catalog(self):
        if not (ROOT / "species_catalog.sqlite").is_file():
            messagebox.showinfo(
                "物种查询",
                "请先在源码目录运行 python prepare_assets.py eva broad catalog。",
                parent=self.window,
            )
            return
        if self.catalog_window is not None and self.catalog_window.win.winfo_exists():
            self.catalog_window.win.lift()
            self.catalog_window.entry.focus_set()
            return
        try:
            self.catalog_window = CatalogWindow(self.window)
        except Exception as exc:
            messagebox.showerror("物种查询", "目录加载失败：" + str(exc), parent=self.window)

    def close(self):
        if self.catalog_window is not None and self.catalog_window.win.winfo_exists():
            self.catalog_window.close()
        if self.drop is not None:
            self.drop.close()
        self.window.destroy()

    def _button(self, parent, text, cmd, bg, hover, fg, bordered=False):
        button = tk.Button(
            parent,
            text=text,
            command=cmd,
            bg=bg,
            fg=fg,
            cursor="hand2",
            activebackground=hover,
            activeforeground=fg,
            bd=1 if bordered else 0,
            relief="solid" if bordered else "flat",
            padx=9,
            pady=8,
            font=(FONT, 11, "bold"),
            highlightthickness=0,
        )
        button.bind("<Enter>", lambda e: button.config(bg=hover))
        button.bind("<Leave>", lambda e: button.config(bg=bg))
        return button

    @property
    def ink(self):
        return self.grid_images[self.mode.get()]

    def select_mode(self, mode):
        self.mode.set(mode)
        self.change_mode()

    def _paint_confidence(self, event=None):
        w = max(1, self.conf_bar.winfo_width())
        self.conf_bar.delete("all")
        self.conf_bar.create_rectangle(0, 1, w, 9, outline="", fill="#e6eef2")
        if self.conf_value is not None:
            c = max(0.0, min(1.0, self.conf_value))
            fill = TEAL if c >= 0.35 else "#cc8b3f"
            self.conf_bar.create_rectangle(0, 1, w * c, 9, outline="", fill=fill)

    def _set_result(self, text="等待识别", confidence=None, uncertain=False, status=None):
        broad = self.mode.get() in BROAD_MODES
        self.result.configure(
            text=text, fg="#9b661d" if uncertain else INK, font=(FONT, 11 if broad else 15, "bold")
        )
        self.conf_value = None if broad else confidence
        if broad:
            # Cosine similarity is a model retrieval score, not a probability;
            # never represent it as a percentage or a confidence meter.
            self.conf_bar.pack_forget()
            self.conf_text.configure(text="相似度（非置信度）  —")
            if not self.conf_text.winfo_manager():
                self.conf_text.pack(before=self.conf_help, fill=tk.X, padx=18, pady=(9, 5))
            self.conf_help.configure(
                text="以下是图像与物种名称的相似度排序，不能确认物种。请用精细动物或精细植物模式进一步核对。"
            )
        else:
            note = "置信度只描述这次预测，不代表测试集准确率。"
            if self.mode.get() == "plant":
                note += "请勿据此判断能否食用或用药。"
            self.conf_help.configure(text=note)
            if not self.conf_bar.winfo_manager():
                self.conf_bar.pack(before=self.conf_help, fill=tk.X, padx=18, pady=(0, 8))
            if confidence is None:
                self.conf_text.configure(text="模型置信度  —")
                if not self.conf_text.winfo_manager():
                    self.conf_text.pack(before=self.conf_bar, fill=tk.X, padx=18, pady=(9, 5))
            else:
                self.conf_text.pack_forget()
        if status is None:
            status = (
                "结果不确定"
                if uncertain
                else ("识别完成" if confidence is not None else "等待输入")
            )
        self.status.configure(
            text=status,
            bg="#fff2df" if uncertain else TEAL_PALE,
            fg="#9b661d" if uncertain else TEAL_DARK,
        )
        self._paint_confidence()

    def _set_broad_result(self, label, similarity):
        self._set_result(
            "物种候选（未确认）\n" + str(label), uncertain=True, status="候选列表 · 未确认"
        )
        self.result.configure(fg=INK)
        self.conf_text.configure(text=f"首项相似度（非置信度）  {float(similarity):.3f}")

    def redraw(self):
        mode = self.mode.get()
        self.canvas.delete("placeholder")
        if mode in PHOTO_MODES:
            if self.photo_image is None:
                picture = Image.new("RGB", (DISPLAY, DISPLAY), (16, 27, 36))
            else:
                picture = contain_center(self.photo_image, DISPLAY, (16, 27, 36))
        else:
            picture = self.ink.resize((DISPLAY, DISPLAY), Image.Resampling.NEAREST)
        self.tk_photo = ImageTk.PhotoImage(picture)
        self.canvas.itemconfigure(self.canvas_item, image=self.tk_photo)
        if mode in PHOTO_MODES and self.photo_image is None:
            c, size = DISPLAY / 2, DISPLAY
            self.canvas.create_rectangle(
                30,
                30,
                size - 30,
                size - 30,
                outline="#44616e",
                dash=(6, 5),
                width=2,
                tags="placeholder",
            )
            self.canvas.create_rectangle(
                c - 23, c - 56, c + 23, c - 12, outline="#9cb8c4", width=2, tags="placeholder"
            )
            self.canvas.create_line(
                c - 15,
                c - 19,
                c - 4,
                c - 31,
                c + 4,
                c - 23,
                c + 15,
                c - 38,
                c + 19,
                c - 31,
                fill="#9cb8c4",
                width=2,
                tags="placeholder",
            )
            self.canvas.create_text(
                c,
                c + 16,
                text="将图片拖到这里",
                fill="#e5f1f7",
                font=(FONT, 15, "bold"),
                tags="placeholder",
            )
            self.canvas.create_text(
                c,
                c + 46,
                text="或点击右侧「导入图片」",
                fill="#a4bdc8",
                font=(FONT, 10),
                tags="placeholder",
            )
        elif mode not in PHOTO_MODES and ink_bbox(self.ink) is None:
            self.canvas.create_text(
                DISPLAY / 2,
                DISPLAY / 2 - 10,
                text="在此绘制",
                fill="#687a86",
                font=(FONT, 15),
                tags="placeholder",
            )
            self.canvas.create_text(
                DISPLAY / 2,
                DISPLAY / 2 + 21,
                text="也可以拖入图片",
                fill="#687a86",
                font=(FONT, 10),
                tags="placeholder",
            )
        name = self.photo_name if mode in PHOTO_MODES else self.image_names[mode]
        if name:
            if len(name) > 55:
                name = "…" + name[-54:]
            self.input_filename.configure(text="输入文件 · " + name)
        else:
            self.input_filename.configure(text="支持 JPG / PNG / BMP / WebP 等图像文件")

    def change_mode(self):
        self.last_point = None
        mode = self.mode.get()
        titles = {key: title for key, title, _ in MODES}
        hints = {
            "sketch": "64×64 画布 · 绘制动物简笔画，也可导入图片",
            "plant": "植物照片 · 原图离线识别",
            "species": "动物照片 · 原图离线识别",
            "broad": "广谱动物检索 · 请先准备动物索引",
            "plant_broad": "广谱植物检索 · 请先准备植物索引",
        }
        for m, (tile, title, sub) in self.mode_buttons.items():
            active = m == mode
            color = TEAL if active else PAPER
            tile.configure(bg=color, highlightbackground=TEAL if active else LINE)
            title.configure(bg=color, fg="white" if active else INK)
            sub.configure(bg=color, fg="#d7f7f6" if active else MUTED)
        if mode in BROAD_MODES:
            self.usage.pack_forget()
        elif not self.usage.winfo_manager():
            self.usage.pack(fill=tk.X, padx=18, pady=(10, 12))
        self.workspace_title.config(text=titles[mode])
        self.input_tag.config(text="原图识别" if mode in PHOTO_MODES else "64 × 64")
        try:
            if mode == "plant":
                from animal_species import plant_count

                hints[mode] = f"支持 {plant_count():,} 个植物学名 · 原图离线识别"
            elif mode == "species":
                from animal_species import animal_count

                hints[mode] = f"支持 {animal_count():,} 种动物 · 物种级离线识别"
            elif mode in BROAD_MODES:
                from animal_broad import broad_count

                kind, group = ("plant", "植物") if mode == "plant_broad" else ("animal", "动物")
                hints[mode] = f"检索 {broad_count(kind):,} 个{group}名称 · 仅供候选参考"
        except (OSError, ValueError, ImportError):
            pass
        self.hint.config(text=hints[mode])
        self._set_result()
        self.canvas.config(cursor="arrow" if mode in PHOTO_MODES else "crosshair")
        self.redraw()

    @staticmethod
    def grid_point(event):
        return (max(0, min(GRID - 1, event.x // SCALE)), max(0, min(GRID - 1, event.y // SCALE)))

    def brush(self, point, previous=None):
        width = 2
        x, y = point
        draw = ImageDraw.Draw(self.ink)
        if previous is not None:
            draw.line((previous, point), fill=255, width=width)
        r0, r1 = width // 2, (width - 1) // 2
        draw.ellipse((x - r0, y - r0, x + r1, y + r1), fill=255)
        self.redraw()

    def start_draw(self, event):
        mode = self.mode.get()
        if mode in PHOTO_MODES:
            return
        self.image_names[mode] = ""
        self.last_point = self.grid_point(event)
        self.brush(self.last_point)
        self._set_result(status="可以开始识别")

    def drawing(self, event):
        if self.mode.get() in PHOTO_MODES or self.last_point is None:
            return
        p = self.grid_point(event)
        self.brush(p, self.last_point)
        self.last_point = p

    def stop_draw(self, event=None):
        self.last_point = None

    def predict(self):
        mode = self.mode.get()
        if mode in PHOTO_MODES and self.photo_image is None:
            group = "植物" if mode in ("plant", "plant_broad") else "动物"
            self._set_result(f"请先导入一张{group}照片")
            return
        if mode not in PHOTO_MODES and ink_bbox(self.ink) is None:
            self._set_result("请先绘画或导入图片")
            return
        try:
            self._set_result("识别中…", status="正在推理")
            self.window.update_idletasks()
            if mode == "plant":
                from animal_species import predict_plant

                label, confidence = predict_plant(self.photo_image)
            elif mode == "sketch":
                from animal_sketch import predict_sketch

                label, confidence = predict_sketch(self.ink)
            elif mode == "species":
                from animal_species import predict_species

                label, confidence = predict_species(self.photo_image)
            elif mode in BROAD_MODES:
                from animal_broad import predict_broad

                kind = "plant" if mode == "plant_broad" else "animal"
                label, similarity = predict_broad(self.photo_image, kind)
                self._set_broad_result(label, similarity)
                return
            else:
                raise ValueError("未识别的模式")
            if label.startswith(("暂未", "尚未")):
                self._set_result(label, uncertain=True, status="结果不确定")
                return
            uncertain = confidence < 0.35
            if uncertain:
                self._set_result(
                    f"{label}（不确定）\n模型置信度：{confidence:.1%}", confidence, True
                )
            else:
                self._set_result(f"识别结果：{label}\n模型置信度：{confidence:.2%}", confidence)
        except FileNotFoundError:
            command = {
                "plant": "python prepare_assets.py eva",
                "sketch": "python train_animals_sketch.py",
                "plant_broad": "python prepare_assets.py broad plants",
                "species": "python prepare_assets.py eva",
                "broad": "python prepare_assets.py broad",
            }[mode]
            self._set_result("请先准备模型", status="缺少资源")
            messagebox.showinfo("请先准备模型", "在源码目录运行\n" + command, parent=self.window)
        except Exception as exc:
            self._set_result("识别失败", status="识别失败")
            messagebox.showerror("识别失败", str(exc), parent=self.window)

    def import_image(self):
        path = filedialog.askopenfilename(
            title="选择需要识别的图片", filetypes=FORMAT_FILTER, parent=self.window
        )
        if path:
            self.load_image(path)

    def _on_files_dropped(self, paths):
        # Windows passes real Unicode paths (including spaces). Ignore folders,
        # select the first valid image; a single-image classifier is deliberate.
        for path in paths:
            p = Path(path)
            if p.is_file() and p.suffix.lower() in {
                ".png",
                ".jpg",
                ".jpeg",
                ".bmp",
                ".webp",
                ".gif",
                ".tif",
                ".tiff",
                ".ico",
                ".jfif",
            }:
                self.load_image(p)
                return
        self._set_result("拖入的文件不是支持的图像", status="请重新选择")

    def load_image(self, path):
        try:
            mode = self.mode.get()
            with Image.open(path) as source:
                if mode in PHOTO_MODES:
                    rgba = ImageOps.exif_transpose(source).convert("RGBA")
                    bg = Image.new("RGBA", rgba.size, "white")
                    bg.alpha_composite(rgba)
                    self.photo_image = bg.convert("RGB")
                    self.photo_name = Path(path).name
                else:
                    self.grid_images[mode] = normalize_imported_ink(source)
                    self.image_names[mode] = Path(path).name
            self.last_point = None
            self.redraw()
            self.predict()
        except Exception as exc:
            messagebox.showerror("图片导入失败", str(exc), parent=self.window)

    def clear(self):
        mode = self.mode.get()
        if mode in PHOTO_MODES:
            self.photo_image = None
            self.photo_name = ""
        else:
            self.grid_images[mode] = Image.new("L", (GRID, GRID), 0)
            self.image_names[mode] = ""
        self.last_point = None
        self.redraw()
        self._set_result()


def main():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    window = tk.Tk()
    RecognitionApp(window)
    window.mainloop()


if __name__ == "__main__":
    main()
