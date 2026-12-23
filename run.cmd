@echo off
rem Usage: .\run src.stream up     (same as: python -m src.stream up, inside the project environment)
set PYTHONUTF8=1
"D:\uv\envs\mini-recsys\Scripts\python.exe" -m %*
