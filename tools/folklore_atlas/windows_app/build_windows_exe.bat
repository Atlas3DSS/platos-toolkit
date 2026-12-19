@echo off
title Build FolkloreAtlas.exe (Windows Standalone Desktop App)
echo === Building FolkloreAtlas.exe (Single-File Windows App with Monkey Ball Collar) ===
where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python 3.10+ not found on PATH. Install Python from python.org or double-click Folklore_Atlas_Workbench.html directly!
  pause
  exit /b 1
)
copy /Y ..\Folklore_Atlas_Workbench.html Folklore_Atlas_Workbench.html >nul
python -m pip install --quiet --upgrade pyinstaller
python -m PyInstaller --noconfirm --onefile --windowed --name FolkloreAtlas --add-data "Folklore_Atlas_Workbench.html;." folklore_atlas_desktop.py
echo.
echo DONE! Your standalone Windows app is ready at: dist\FolkloreAtlas.exe
echo Double-click dist\FolkloreAtlas.exe to launch with Google/Anthropic/OpenAI Monkey-Ball support!
pause
