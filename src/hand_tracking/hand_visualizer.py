import cv2
import numpy as np
from typing import List, Tuple

class HandVisualizer:
    def __init__(self):
        """Initialize the HandVisualizer with default drawing settings."""
        # Colors for visualization
        self.LANDMARK_COLOR = (0, 255, 0)  # Green
        self.CONNECTION_COLOR = (255, 0, 0)  # Blue
        self.TEXT_COLOR = (255, 255, 255)  # White
        
        # Landmark connections for hand skeleton
        self.CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index finger
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle finger
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring finger
            (0, 17), (17, 18), (18, 19), (19, 20)  # Pinky
        ]
        
    def draw_landmarks(self, 
                      frame: np.ndarray,
                      landmarks: List[Tuple[float, float, float]],
                      finger_count: int) -> np.ndarray:
        """
        Draw hand landmarks, connections, and finger count on the frame.
        
        Args:
            frame: Input image
            landmarks: List of landmark coordinates
            finger_count: Number of extended fingers

        Returns:
            Annotated image
        """
        if not landmarks:
            return frame
            
        h, w, _ = frame.shape
        
        # Draw connections
        for start_idx, end_idx in self.CONNECTIONS:
            start_point = tuple(map(int, [landmarks[start_idx][0] * w,
                                        landmarks[start_idx][1] * h]))
            end_point = tuple(map(int, [landmarks[end_idx][0] * w,
                                      landmarks[end_idx][1] * h]))
            cv2.line(frame, start_point, end_point, self.CONNECTION_COLOR, 2)
        
        # Draw landmarks
        for lm in landmarks:
            point = tuple(map(int, [lm[0] * w, lm[1] * h]))
            cv2.circle(frame, point, 5, self.LANDMARK_COLOR, cv2.FILLED)
        
        # Draw finger count
        cv2.putText(frame, f'Fingers: {finger_count}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, self.TEXT_COLOR, 2)
        
        return frame
    
    def draw_hand_box(self,
                     frame: np.ndarray,
                     landmarks: List[Tuple[float, float, float]]) -> np.ndarray:
        """
        Draw a bounding box around the detected hand.
        
        Args:
            frame: Input image
            landmarks: List of landmark coordinates

        Returns:
            Image with bounding box
        """
        if not landmarks:
            return frame
            
        h, w, _ = frame.shape
        
        # Get bounding box coordinates
        x_coords = [lm[0] * w for lm in landmarks]
        y_coords = [lm[1] * h for lm in landmarks]
        
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        
        # Add padding
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        # Draw bounding box
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max),
                     (0, 255, 255), 2)
        
        return frame
    
    def add_fps_counter(self,
                       frame: np.ndarray,
                       fps: float) -> np.ndarray:
        """
        Add FPS counter to the frame.
        
        Args:
            frame: Input image
            fps: Current frames per second

        Returns:
            Image with FPS counter
        """
        cv2.putText(frame, f'FPS: {int(fps)}', (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, self.TEXT_COLOR, 2)
        return frame