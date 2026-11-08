#!/usr/bin/env bash
# Production packaging script for OpenFOAM Studio
# Builds standalone desktop bundle via PyInstaller and creates a distributable archive / macOS .dmg

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

echo "========================================================"
echo "  OpenFOAM Studio — Production Release Builder"
echo "========================================================"

echo "[1/3] Running automated unit & headless GUI test suite..."
QT_QPA_PLATFORM=offscreen PYVISTA_OFF_SCREEN=true uv run python -m unittest discover -s tests -v

echo "[2/3] Ensuring PyInstaller is installed in build environment..."
uv pip install pyinstaller

echo "[3/3] Building standalone desktop application..."
uv run pyinstaller packaging/openfoam-studio.spec --noconfirm --clean

if [[ "$(uname -s)" == "Darwin" && -d "dist/OpenFOAM Studio.app" ]]; then
    DMG_PATH="dist/OpenFOAM-Studio-macOS-arm64.dmg"
    rm -f "${DMG_PATH}"
    echo "Creating macOS disk image: ${DMG_PATH}..."
    hdiutil create -volname "OpenFOAM Studio" \
        -srcfolder "dist/OpenFOAM Studio.app" \
        -ov -format UDZO "${DMG_PATH}"
    echo "✅ macOS bundle ready: ${DMG_PATH}"
else
    echo "✅ Standalone distribution ready in: dist/OpenFOAM-Studio"
fi
