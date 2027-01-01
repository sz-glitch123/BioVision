"""Exercise the actual offline UI, classifier, Win32 drops and catalog."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time
import tkinter as tk
import traceback
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

import desktop_ui


def seven():
    """Synthetic stroke fixture retained for historical preprocessing tests."""
    image = Image.new("L", (128, 128), 255)
    ImageDraw.Draw(image).line([(26, 28), (97, 28), (51, 106)], fill=0, width=10, joint="curve")
    return image


def send_drop(app, image):
    """Send a real WM_DROPFILES message to this process's own canvas."""
    class DropFiles(ctypes.Structure):
        _fields_ = [
            ("offset", wintypes.DWORD), ("point", wintypes.POINT),
            ("nonclient", wintypes.BOOL), ("wide", wintypes.BOOL),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    kernel.GlobalAlloc.restype = ctypes.c_void_p
    kernel.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel.GlobalLock.restype = ctypes.c_void_p
    kernel.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel.GlobalFree.argtypes = [ctypes.c_void_p]
    send = ctypes.WinDLL("user32", use_last_error=True).SendMessageW
    send.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
    send.restype = ctypes.c_ssize_t
    payload = (str(image.resolve()) + "\0\0").encode("utf-16-le")
    header = DropFiles(ctypes.sizeof(DropFiles), wintypes.POINT(24, 24), 0, 1)
    handle = kernel.GlobalAlloc(0x42, header.offset + len(payload))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    addr = kernel.GlobalLock(handle)
    if not addr:
        kernel.GlobalFree(handle)
        raise ctypes.WinError(ctypes.get_last_error())
    ctypes.memmove(addr, ctypes.byref(header), header.offset)
    ctypes.memmove(addr + header.offset, payload, len(payload))
    kernel.GlobalUnlock(handle)
    send(app.canvas.winfo_id(), 0x233, handle, 0)
    deadline = time.monotonic() + 4
    while app.drop.paths and time.monotonic() < deadline:
        app.window.update()
        time.sleep(0.02)


def check(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    for mode in ("species", "extra", "broad", "plant", "plant-broad", "drop", "report"):
        parser.add_argument("--" + mode, type=Path)
    parser.add_argument("--sketch", action="store_true")
    parser.add_argument("--catalog", action="store_true")
    args = parser.parse_args(argv)
    result = {"success": False, "frozen": bool(getattr(sys, "frozen", False))}
    torch = desktop_ui.torch
    try:
        torch.set_num_threads(4)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            result["gpu"] = torch.cuda.get_device_name(0)
        exercise(args, result)
        if torch.cuda.is_available():
            result["allocated_bytes"] = torch.cuda.max_memory_allocated()
            result["reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["success"] = True
    except Exception:
        result["error"] = traceback.format_exc()
        raise
    finally:
        output = json.dumps(result, ensure_ascii=False, indent=2)
        # Console pipes on Windows can use encodings such as GBK. Keep the report in UTF-8.
        print(json.dumps(result, ensure_ascii=True), flush=True)
        if args.report:
            with args.report.open("x", encoding="utf-8") as out:
                out.write(output)


def exercise(args, result):
    window = tk.Tk()
    window.withdraw()
    app = desktop_ui.RecognitionApp(window)
    window.update()
    if app.header_logo is None or not app.window_icon_loaded:
        raise RuntimeError("Missing project artwork")
    errors = []
    window.report_callback_exception = lambda _t, value, _tb: errors.append(str(value))

    def fail(title, text, **kwargs):
        errors.append(f"{title} {text}")

    def require(ok, message):
        if errors or not ok:
            raise RuntimeError(str(errors or message))

    def check_photo(path, key):
        text = app.result.cget("text")
        result[key] = text
        require(any(t in text for t in ("置信度", "物种候选", "暂未")), text)
        with Image.open(path) as source:
            original = ImageOps.exif_transpose(source)
            require(app.photo_image.size == original.size, "Input resized to canvas")
        if app.mode.get() in desktop_ui.BROAD_MODES:
            require("3." in text and "相似度" in app.conf_text.cget("text"), text)
            result[key + "_score"] = app.conf_text.cget("text")

    try:
        with (
            patch.object(desktop_ui.messagebox, "showerror", fail),
            patch.object(desktop_ui.messagebox, "showinfo", fail),
            TemporaryDirectory() as temp,
        ):
            result["title"] = window.title()
            result["modes"] = list(app.mode_buttons)
            require(window.title() == "动植物识别", result["title"])
            modes = {"species", "plant", "sketch", "broad", "plant_broad"}
            require(set(app.mode_buttons) == modes, result["modes"])
            for mode in modes:
                app.select_mode(mode)
                app.clear_button.invoke()
                window.update()
                require(app.mode.get() == mode, mode)
            if args.sketch:
                app.select_mode("sketch")
                ImageDraw.Draw(app.ink).ellipse((12, 18, 51, 55), outline=255, width=3)
                app.predict_button.invoke()
                result["sketch"] = app.result.cget("text")
                require("置信度" in result["sketch"], result["sketch"])
            for key in ("species", "extra", "plant", "broad", "plant_broad"):
                photo = getattr(args, key)
                if photo:
                    app.select_mode("species" if key == "extra" else key)
                    with patch.object(desktop_ui.filedialog, "askopenfilename", return_value=str(photo)):
                        app.import_button.invoke()
                    check_photo(photo, key)
            if args.drop:
                require(app.drop.available, "Win32 drop callback missing")
                app.select_mode("plant")
                app.clear()
                path = Path(temp) / ("Plant drop example" + args.drop.suffix)
                shutil.copyfile(args.drop, path)
                send_drop(app, path)
                require(app.photo_name == path.name, "Drag and drop failed")
                check_photo(path, "drop")
                if args.drop == args.plant:
                    require(result["drop"] == result["plant"], "Inconsistent import paths")
            if args.catalog:
                app.catalog_button.invoke()
                window.update()
                require(app.catalog_window is not None, "No catalog")
                cat = app.catalog_window
                for term, kind, mode, name in (
                    ("灯塔水母", "动物", "广谱候选", "Turritopsis dohrnii"),
                    ("Leptura quadrifasciata", "动物", "精细分类", "Leptura quadrifasciata"),
                    ("向日葵", "植物", "精细分类", "Helianthus annuus"),
                    ("Sacred Lotus", "植物", "精细分类", "Nelumbo nucifera"),
                    ("荷花", "植物", "全部模式", "Nelumbo nucifera"),
                    ("Monstera deliciosa", "植物", "精细分类", "Monstera deliciosa"),
                    ("银杏", "植物", "广谱候选", "Ginkgo biloba"),
                    ("Ginkgo biloba", "植物", "精细分类", None),
                    ("Helianthus annuus", "动物", "全部模式", None),
                ):
                    cat.kingdom.set(kind)
                    cat.filter.set(mode)
                    cat.q.set(term)
                    cat.submit()
                    require((cat.rows[0][0] if cat.rows else None) == name, term)
                cat.q.set("")
                counts = {}
                for kind, mode, count in (
                    ("植物", "精细分类", 4271), ("植物", "广谱候选", 333494),
                    ("动物", "广谱候选", 438540), ("动物", "手绘动物", 8),
                    ("动物", "精细分类", None),
                ):
                    cat.kingdom.set(kind)
                    cat.filter.set(mode)
                    cat.submit()
                    counts[kind + mode] = cat.total
                    require(cat.total == count if count else cat.total >= 5388, counts)
                cat.move(1)
                require(cat.page == 1 and len(cat.rows) == 80, "Pagination")
                result["catalog"] = counts
                cat.close()
            require(not errors, "Tk callback errors")
    finally:
        app.close()
