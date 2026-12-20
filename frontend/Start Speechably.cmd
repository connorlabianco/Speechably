@echo off
cd /d "%~dp0"
set "STUDIO_PORT=8799"
echo Leave this window open and visit http://127.0.0.1:8799
node local.cjs
pause
