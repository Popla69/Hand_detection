import time
import numpy as np
from typing import List, Tuple, Union

class FPSCounter:
    def __init__(self):
        """Initialize FPS counter."""
        self.prev_time = 0
        self.fps_history = []
        self.max_history = 30  # Average over last 30 frames
        
    def update(self) -> float:
        """
        Update FPS calculation.
        
        Returns:
            Current FPS
        """
        current_time = time.time()
        if self.prev_time == 0:
            self.prev_time = current_time
            return 0
            
        fps = 1 / (current_time - self.prev_time)
        self.fps_history.append(fps)
        
        if len(self.fps_history) > self.max_history:
            self.fps_history.pop(0)
            
        self.prev_time = current_time
        return np.mean(self.fps_history)

def calculate_finger_angles(landmarks: List[Tuple[float, float, float]]) -> List[float]:
    """
    Calculate angles between finger joints for gesture recognition.
    
    Args:
        landmarks: List of hand landmarks

    Returns:
        List of angles for each finger
    """
    def calculate_angle(p1: Tuple[float, float, float],
                       p2: Tuple[float, float, float],
                       p3: Tuple[float, float, float]) -> float:
        """Calculate angle between three points."""
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])
        
        cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle = np.arccos(np.clip(cosine, -1.0, 1.0))
        return np.degrees(angle)
    
    # Calculate angles for each finger
    angles = []
    
    # Fingers (index, middle, ring, pinky)
    finger_landmarks = [(8,7,6), (12,11,10), (16,15,14), (20,19,18)]
    
    for tip, mid, base in finger_landmarks:
        angle = calculate_angle(
            landmarks[tip],
            landmarks[mid],
            landmarks[base]
        )
        angles.append(angle)
        
    return angles

def smooth_landmarks(current: List[Tuple[float, float, float]],
                    previous: List[Tuple[float, float, float]],
                    smoothing: float = 0.5) -> List[Tuple[float, float, float]]:
    """
    Apply exponential smoothing to landmark positions.
    
    Args:
        current: Current frame landmarks
        previous: Previous frame landmarks
        smoothing: Smoothing factor (0-1)

    Returns:
        Smoothed landmark positions
    """
    if not previous:
        return current
        
    smoothed = []
    for curr, prev in zip(current, previous):
        x = smoothing * curr[0] + (1 - smoothing) * prev[0]
        y = smoothing * curr[1] + (1 - smoothing) * prev[1]
        z = smoothing * curr[2] + (1 - smoothing) * prev[2]
        smoothed.append((x, y, z))
        
    return smoothed

def detect_gesture(finger_count: int,
                  angles: List[float]) -> Union[str, None]:
    """
    Detect predefined hand gestures based on finger count and angles.
    
    Args:
        finger_count: Number of extended fingers
        angles: List of angles between finger joints

    Returns:
        Gesture name if recognized, None otherwise
    """
    # Basic gesture recognition rules
    if finger_count == 0:
        return "fist"
    elif finger_count == 1 and angles[0] < 30:  # Index finger pointing
        return "pointing"
    elif finger_count == 2 and angles[0] < 30 and angles[1] < 30:
        return "peace"
    elif finger_count == 5:
        return "open_palm"
    return None