# PyInstaller spec for the CPU build (T3.1): .venv/Scripts/pyinstaller.exe packaging/vto.spec --noconfirm
# torch / transformers / diffusers are excluded (several GB): the packaged app cuts garments out
# with rembg on the CPU and disables HD snapshot. MediaPipe models download on first run.
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = SPECPATH + "/.."
# matplotlib stays: mediapipe.tasks.vision imports it.
EXCLUDE = ["torch", "torchvision", "transformers", "diffusers", "accelerate", "timm", "kornia",
           "triton", "tensorflow", "IPython", "jupyter", "tkinter", "pytest"]

a = Analysis(
    [ROOT + "/app/main.py"],
    pathex=[ROOT],
    datas=collect_data_files("mediapipe") + collect_data_files("rembg"),
    binaries=collect_dynamic_libs("mediapipe") + collect_dynamic_libs("onnxruntime"),
    hiddenimports=["rembg.sessions", "onnxruntime"],
    excludes=EXCLUDE,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="VirtualTryOn", console=False,
          icon=None, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="VirtualTryOn", upx=False)
