# Hand Tracking and Finger Counting System

A sophisticated hand tracking and finger counting system using MediaPipe's hand landmark detection. This system implements a robust approach for real-time hand tracking and finger counting that works reliably in various conditions.

## Features

- Real-time hand tracking using MediaPipe Hands
- Accurate finger counting based on anatomical hand landmarks
- Robust against varying lighting conditions and backgrounds
- Works with different skin tones and hand orientations
- Temporal smoothing for stable detection
- Visual feedback with hand skeleton visualization

## Requirements

- Python 3.8+
- OpenCV
- MediaPipe
- NumPy

## Installation

1. Clone this repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the main script:
```bash
python src/main.py
```

- Press 'q' to quit the application
- Press 'v' to toggle visualization mode

## Technical Details

The system implements a landmark-based hand tracking approach with the following pipeline:

1. Frame Capture: Webcam input at 30 FPS
2. Hand Region Detection: Palm detection for initial localization
3. Landmark Inference: 21 3D points detection for hand skeleton
4. Noise Rejection: Confidence-based filtering
5. Landmark Stabilization: Temporal smoothing
6. Finger State Analysis: Geometric analysis of finger positions
7. Gesture Recognition: Optional hand gesture detection