"""Entry point: python -m app.main [--camera N] [--pose full|lite]"""
from __future__ import annotations

import argparse
import sys

from app.core import paths

paths.init()  # must run before any torch / huggingface import


def ensure_models_with_dialog() -> bool:
    """First run: download the MediaPipe models with a progress dialog."""
    from app.core import models
    if not models.missing():
        return True
    from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

    dlg = QProgressDialog("Mengunduh model pertama kali…", None, 0, 100)
    dlg.setWindowTitle("Virtual Try-On")
    dlg.setMinimumDuration(0)
    dlg.show()

    def progress(name, done, total):
        dlg.setLabelText(f"Mengunduh {name}…")
        dlg.setValue(int(done * 100 / total) if total else 0)
        QApplication.processEvents()

    try:
        models.ensure(progress=progress)
    except Exception as e:
        QMessageBox.critical(None, "Virtual Try-On", f"Gagal mengunduh model:
{e}")
        return False
    finally:
        dlg.close()
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None, help="default: last used (settings.json)")
    ap.add_argument("--pose", choices=["full", "lite"], default=None)
    ap.add_argument("--image", help="use a still image instead of the webcam (testing)")
    ap.add_argument("--garment", help="garment PNG with alpha; anchors read from the sibling .json")
    ap.add_argument("--smoke", type=float, default=0,
                    help="run N seconds, save a window grab to <data>/logs/smoke.png, print stats, exit")
    args = ap.parse_args(argv)

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from app.ui.main_window import MainWindow

    app = QApplication(sys.argv[:1])
    if not ensure_models_with_dialog():
        return 1
    win = MainWindow(camera_index=args.camera, pose_variant=args.pose, image=args.image,
                     garment=args.garment)
    win.show()
    if args.smoke > 0:
        def finish():
            out = paths.logs_dir() / "smoke.png"
            win.grab().save(str(out))
            print("smoke:", " | ".join(win.view.overlay_lines), "| message:", win.view.message,
                  "| grab:", out, flush=True)
            win.close()
        QTimer.singleShot(int(args.smoke * 1000), finish)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
