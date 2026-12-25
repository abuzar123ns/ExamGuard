# -*- mode: python ; coding: utf-8 -*-
import os
import glob
from PyInstaller.utils.hooks import collect_all

datas = [('yolov8n.pt', '.'), ('face_landmarker.task', '.'), ('hand_landmarker.task', '.'), ('chup.mp3', '.'), ('alarm.mp3', '.'), ('faudio.mp3', '.'), ('idhardekh.mp3', '.'), ('paudio.mp3', '.')]
binaries = []
hiddenimports = ['mediapipe.tasks.c', 'mediapipe.tasks.python']
tmp_ret = collect_all('mediapipe')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cvzone')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('ultralytics')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('torchvision')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]

# Explicitly include torchvision native extensions (.pyd) and DLLs
# (torchvision 0.29+ uses _C_stable.pyd / image_stable.pyd which PyInstaller misses)
import torchvision as _tv
_tv_dir = os.path.dirname(_tv.__file__)
for _ext in ('*.pyd', '*.dll'):
    for _bin_path in glob.glob(os.path.join(_tv_dir, _ext)):
        binaries.append((_bin_path, 'torchvision'))


a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='ExamGuard',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='ExamGuard',
)
