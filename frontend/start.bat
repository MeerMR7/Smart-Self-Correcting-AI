@echo off
cd /d "%~dp0"

if exist ".env.local" goto SKIPENV
echo No .env.local found - copying .env.local.example.
copy .env.local.example .env.local
:SKIPENV

if exist "node_modules" goto SKIPNPM
echo Installing dependencies (first run only takes a minute)...
call npm install
:SKIPNPM

echo.
echo Starting frontend at http://localhost:3000
echo Make sure the backend is already running at http://localhost:8000
echo Press CTRL+C to stop.
echo.
call npm run dev
