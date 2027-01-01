@echo off
chcp 65001 >nul
wsl.exe bash -lc "cd /home/process/dsh_Workspace/projects/game/mortal-c && /home/process/repo/Mortal/miniconda3/bin/python3 -u -m tools.advisor.session_start"
echo.
pause
