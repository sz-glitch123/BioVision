"""Windows launch point shared by source and PyInstaller builds."""

import multiprocessing
import os
import sys
import traceback


def offline_only(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}:
        raise PermissionError("Network disabled during offline recognition")


def main():
    multiprocessing.freeze_support()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    sys.addaudithook(offline_only)
    try:
        import desktop_ui

        torch = desktop_ui.torch
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(0.72)

        if "--smoke-test" in sys.argv:
            from smoke_test import check

            check(sys.argv[1:])
        else:
            desktop_ui.main()
    except Exception as exc:
        traceback.print_exc()
        if "--smoke-test" not in sys.argv:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("启动失败", str(exc), parent=root)
            root.destroy()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
