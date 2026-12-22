@echo off
title Launch Folklore Atlas Workbench (Windows)
where python >nul 2>nul
if not errorlevel 1 (
  python "%~dp0folklore_atlas_desktop.py"
  exit /b 0
)
echo Python not found; opening standalone offline Workbench directly in browser...
start "" "%~dp0..\..\..\docs\folklore-workbench.html"
