# Magic Tree Growth

Gesture-controlled procedural tree animation using OpenCV and MediaPipe Hands.

## Run

```powershell
python -m venv venv
.\venv\Scripts\pip install -r MagicTreeGrowth\requirements.txt
cd MagicTreeGrowth
..\venv\Scripts\python.exe main.py
```

Press `ESC` to exit.

You can also run the package directly from the repository root:

```powershell
.\venv\Scripts\python.exe -m MagicTreeGrowth
```

## Gestures

- Right-hand pinch: grow trunk
- Right-hand open: grow branches
- Left-hand pinch: grow leaves
- Left-hand open: bloom flowers
- Both hands open: grow the complete tree
- Both fists: reset tree after a short hold

## Smoke Test

Run a bounded headless loop without opening an OpenCV window:

```powershell
cd MagicTreeGrowth
..\venv\Scripts\python.exe main.py --no-display --synthetic-camera --max-frames 2
```
