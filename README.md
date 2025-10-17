# Face & Hands Detection

A fun Python application using MediaPipe, Numpy, and OpenCV that detects various expressions from the face and hands and displays an image relating to it in real-time

## Features

- Real-time webcam face detection using MediaPipe Face Mesh, and Hand Mesh
- Default, tongue out, smile detection algorithm for Face Mesh
- Double thumbs-up, peace sign, and open palms detection algorithm for Hand Mesh
- Dual window display: Webcam and Image output

## Requirements

- **Python 3.12**
- Webcam (built-in or USB)
- Images for:
    - **FACE**
        - Default
        - Tongue Out
        - Smile
    - **HAND**
        - Double thumbs-up
        - Peace sign
        - Open palms

## Installation

1. **Install Python dependencies (using Python 3.12's pip):**

   ```bash
   pip install -r requirements.txt
   ```

2. **Modify your own images:**

   - `default.png` - Default display
   - `double_thumbs_up.png` - Displayed when doing a double thumbs up
   - `open_palms.png` - Displayed when both hands are open and palms are visible
   - `peace.png` - Displayed when doing a peace sign
   - `smile.png` - Displayed when smiling
   - `tongue out.png` - Displayed when tongue is out

## Usage

```
python3.12 main.py
```

### How it works

1. The application opens two windows:
   - **Camera Input**: Shows your live webcam feed with detection status
   - **Image Output**: Displays the appropriate image

2. When your face is detected:
    - If doing nothing > displays default.png
    - If smiling > displays smile.png
    - If showing tongue out > displays tongue_out.png

3. When both one or two hands are detected:
    - If doing a peace sign > displays peace.png
    - If doing a double thumbs up > displays double_thumbs_up.png
    - If showing two open palms > displays open_palms.png


**Reference:** [https://github.com/aaronhubhachen/simple-mediapipe-project](https://github.com/aaronhubhachen/simple-mediapipe-project)
