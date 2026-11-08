# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller production specification for OpenFOAM Studio.

Builds a standalone cross-platform desktop application bundle (.app on macOS,
directory/installer on Windows and Linux) bundling PySide6, PyVista, VTK,
PyQtGraph, and Jinja2.
"""

import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

project_root = Path(SPECPATH).parent
src_dir = project_root / "src"

hidden_imports = (
    collect_submodules("vtkmodules")
    + collect_submodules("pyvista")
    + collect_submodules("pyvistaqt")
    + collect_submodules("pyqtgraph")
    + [
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtSvg",
        "jinja2",
        "numpy",
    ]
)

datas = [
    (str(src_dir / "openfoam_studio" / "themes"), "openfoam_studio/themes"),
] + collect_data_files("pyvista")

a = Analysis(
    [str(project_root / "main.py")],
    pathex=[str(src_dir)],
    binaries=[],
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "pandas"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OpenFOAM-Studio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=True if sys.platform == "darwin" else False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="OpenFOAM-Studio",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="OpenFOAM Studio.app",
        icon=None,
        bundle_identifier="io.openfoamstudio.desktop",
        info_plist={
            "CFBundleName": "OpenFOAM Studio",
            "CFBundleDisplayName": "OpenFOAM Studio",
            "CFBundleVersion": "1.0.0",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
        },
    )
