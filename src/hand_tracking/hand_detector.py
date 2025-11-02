import mediapipe as mp
import numpy as np
import cv2
from typing import List, Tuple, Optional

class HandDetector:
    def __init__(self, 
                 static_mode: bool = False,
                 max_hands: int = 2,
                 min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize the HandDetector with MediaPipe Hands.
        
        Args:
            static_mode: If True, detection runs on every frame
            max_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for landmark tracking
        """
        self.static_mode = static_mode
        self.max_hands = max_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_mode,
            max_num_hands=max_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Initialize temporal smoothing buffers (per-hand)
        self.landmark_history = {}  # hand_index -> list of recent landmark lists
        self.max_history = 5  # Number of frames for smoothing
        
    def find_hands(self, frame: np.ndarray) -> Tuple[np.ndarray, List]:
        """
        Detect hands and landmarks in a frame.
        
        Args:
            frame: Input RGB image

        Returns:
            Tuple containing the annotated image and list of hand landmarks
        """
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb_frame)
        
        all_hands = []
        # Build a list of per-hand dicts pairing landmarks with handedness
        if self.results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(self.results.multi_hand_landmarks):
                landmarks = self._extract_landmarks(hand_landmarks)
                handedness = None
                score = None
                if self.results.multi_handedness and idx < len(self.results.multi_handedness):
                    cls = self.results.multi_handedness[idx].classification[0]
                    handedness = cls.label
                    score = cls.score
                all_hands.append({
                    'landmarks': landmarks,
                    'mp_landmarks': hand_landmarks,
                    'handedness': handedness,
                    'handedness_score': score,
                    'hand_index': idx
                })

        return frame, all_hands

    def _extract_landmarks(self, hand_landmarks) -> List[Tuple[int, int, int]]:
        """
        Extract and normalize hand landmarks from MediaPipe detection.
        
        Args:
            hand_landmarks: MediaPipe hand landmarks

        Returns:
            List of normalized landmark coordinates
        """
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.append((lm.x, lm.y, lm.z))
        return landmarks
        
    def _calculate_3d_distance(self, point1: Tuple[float, float, float], 
                             point2: Tuple[float, float, float]) -> float:
        """Calculate the 3D Euclidean distance between two points."""
        return sum((a - b) ** 2 for a, b in zip(point1, point2)) ** 0.5
    
    def _get_palm_normal(self, landmarks: List[Tuple[float, float, float]]) -> List[float]:
        """Calculate the palm normal vector using wrist and key palm points from provided landmarks."""
        if not landmarks or len(landmarks) < 18:
            return [0, 0, 1]

        # Use wrist and middle finger MCP as reference points
        wrist = [landmarks[0][0], landmarks[0][1], landmarks[0][2]]
        middle_mcp = [landmarks[9][0], landmarks[9][1], landmarks[9][2]]

        # Use index and pinky MCP to get palm plane
        index_mcp = [landmarks[5][0], landmarks[5][1], landmarks[5][2]]
        pinky_mcp = [landmarks[17][0], landmarks[17][1], landmarks[17][2]]

        # Calculate vectors in palm plane
        v1 = [middle_mcp[i] - wrist[i] for i in range(3)]
        v2 = [pinky_mcp[i] - index_mcp[i] for i in range(3)]

        # Calculate normal vector (cross product)
        normal = [
            v1[1] * v2[2] - v1[2] * v2[1],
            v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0]
        ]

        # Normalize the vector
        magnitude = sum(x * x for x in normal) ** 0.5
        if magnitude > 0:
            normal = [x / magnitude for x in normal]

        return normal
    
    def _calculate_angle_between_vectors(self, v1: List[float], v2: List[float]) -> float:
        """Calculate the angle between two 3D vectors in degrees."""
        # Normalize vectors
        def normalize(v):
            mag = sum(x * x for x in v) ** 0.5
            return [x / mag if mag > 0 else 0 for x in v]
            
        v1_norm = normalize(v1)
        v2_norm = normalize(v2)
        
        # Calculate dot product
        dot_product = sum(a * b for a, b in zip(v1_norm, v2_norm))
        
        # Convert to angle
        angle = np.arccos(np.clip(dot_product, -1.0, 1.0))
        return np.degrees(angle)
        
    def _get_palm_center(self, landmarks: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
        """Calculate the center point of the palm from provided landmarks."""
        if not landmarks or len(landmarks) < 18:
            return (0, 0, 0)

        palm_points = [5, 9, 13, 17]
        x = sum(landmarks[i][0] for i in palm_points) / len(palm_points)
        y = sum(landmarks[i][1] for i in palm_points) / len(palm_points)
        z = sum(landmarks[i][2] for i in palm_points) / len(palm_points)
        return (x, y, z)
        
    def _get_palm_up_vector(self, landmarks: List[Tuple[float, float, float]]) -> List[float]:
        """Calculate the up vector of the palm (from wrist to middle finger MCP) from landmarks."""
        if not landmarks or len(landmarks) < 10:
            return [0, -1, 0]

        wrist = landmarks[0]
        middle_mcp = landmarks[9]
        up_vector = [middle_mcp[0] - wrist[0], middle_mcp[1] - wrist[1], middle_mcp[2] - wrist[2]]
        magnitude = sum(x * x for x in up_vector) ** 0.5
        if magnitude > 0:
            up_vector = [x / magnitude for x in up_vector]
        return up_vector
        
    def _point_to_plane_distance(self, 
                               point: Tuple[float, float, float],
                               plane_point: Tuple[float, float, float],
                               plane_normal: List[float]) -> float:
        """Calculate the signed distance from a point to a plane."""
        # Vector from plane point to the point
        vector = [point[i] - plane_point[i] for i in range(3)]
        
        # Project onto normal
        return sum(v * n for v, n in zip(vector, plane_normal))
    
    def count_fingers(self, hand) -> int:
        """
        Count extended fingers based on landmark positions using simple height comparisons.
        
        Args:
            hand: Dictionary containing landmarks and handedness information

        Returns:
            Number of extended fingers
        """
        if isinstance(hand, dict):
            landmarks = hand.get('landmarks')
            handedness = hand.get('handedness')
        else:
            landmarks = hand
            handedness = None

        if not landmarks:
            return 0

        # Get key points for reference
        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        
        # Simple height-based detection for fingers (comparing PIP vs fingertip)
        fingers_extended = []
        
        # Check thumb based on x-position relative to the IP joint
        # The comparison is flipped based on which hand we're looking at
        if handedness == 'Right':
            thumb_extended = thumb_tip[0] < thumb_ip[0]  # Right hand thumb extends to the left
        elif handedness == 'Left':
            thumb_extended = thumb_tip[0] > thumb_ip[0]  # Left hand thumb extends to the right
        else:
            # Fallback for unknown handedness - use distance from wrist
            thumb_dist = self._calculate_3d_distance(thumb_tip, wrist)
            ip_dist = self._calculate_3d_distance(thumb_ip, wrist)
            thumb_extended = thumb_dist > ip_dist
            
        fingers_extended.append(thumb_extended)
        
        # Fingertips are landmarks 8, 12, 16, 20
        # PIP joints are landmarks 6, 10, 14, 18
        fingertips = [8, 12, 16, 20]  # Index, Middle, Ring, Pinky tips
        pip_joints = [6, 10, 14, 18]  # Corresponding PIP joints
        
        # Check each finger
        for tip_idx, pip_idx in zip(fingertips, pip_joints):
            tip = landmarks[tip_idx]
            pip = landmarks[pip_idx]
            
            # A finger is extended if its tip is higher (lower y value) than its PIP joint
            # We make the check a bit more lenient by adding a small threshold
            extended = tip[1] < pip[1] - 0.02  # The smaller the y value, the higher the point
            fingers_extended.append(extended)
            
        # Return the count of extended fingers
        return sum(1 for is_extended in fingers_extended if is_extended)
        
    def _detect_full_hand_extension(self, landmarks: List[Tuple[float, float, float]]) -> bool:
        """
        Detect if the hand appears to be fully extended.
        
        Args:
            landmarks: List of hand landmarks

        Returns:
            True if hand appears fully extended
        """
        if not landmarks:
            return False

        wrist = landmarks[0]
        mcp_points = [landmarks[i] for i in [5, 9, 13, 17]]
        tip_points = [landmarks[i] for i in [8, 12, 16, 20]]

        avg_tip_dist = sum(self._calculate_3d_distance(tip, wrist) for tip in tip_points) / 4
        avg_mcp_dist = sum(self._calculate_3d_distance(mcp, wrist) for mcp in mcp_points) / 4
        extension_ratio = avg_tip_dist / avg_mcp_dist if avg_mcp_dist > 0 else 0

        spread_check = self._check_finger_spread(tip_points, landmarks)
        return extension_ratio > 1.6 and spread_check
        
    def _check_finger_spread(self, tip_points: List[Tuple[float, float, float]], landmarks: List[Tuple[float, float, float]]) -> bool:
        """
        Check if fingers are spread apart (not clustered).
        
        Args:
            tip_points: List of fingertip positions

        Returns:
            True if fingers appear spread apart
        """
        min_spread = float('inf')
        
        # Check distances between adjacent fingertips
        for i in range(len(tip_points) - 1):
            dist = self._calculate_3d_distance(tip_points[i], tip_points[i + 1])
            min_spread = min(min_spread, dist)

        # Use provided landmarks to compute hand scale
        if landmarks and len(landmarks) > 17:
            hand_scale = self._calculate_3d_distance(landmarks[5], landmarks[17])
            if hand_scale > 0:
                return min_spread / hand_scale > 0.18

        return False
    
    def _is_finger_open(self, points: List[Tuple[float, float, float]], landmarks: List[Tuple[float, float, float]] = None) -> bool:
        """
        Simple finger detection based on vertical position of fingertip vs PIP joint
        """
        if not points or len(points) < 2:
            return False
            
        fingertip = points[0]
        pip = points[1]
        
        # A finger is considered extended if its tip is higher than its PIP joint
        # We add a small threshold to make it more reliable
        return fingertip[1] < pip[1] - 0.02  # The smaller the y value, the higher the point
    
    def _is_thumb_open(self, points: List[Tuple[float, float, float]], landmarks: List[Tuple[float, float, float]] = None, handedness: Optional[str] = None) -> bool:
        """
        Simple thumb detection based on x-coordinate relative to IP joint
        """
        if not points or len(points) < 2:
            return False
            
        thumb_tip = points[0]
        thumb_ip = points[1]
        
        if handedness == 'Right':
            return thumb_tip[0] < thumb_ip[0]  # Right hand thumb extends to the left
        elif handedness == 'Left':
            return thumb_tip[0] > thumb_ip[0]  # Left hand thumb extends to the right
        
        # Fallback if handedness is unknown - use distance from base
        return self._calculate_3d_distance(thumb_tip, points[2]) > self._calculate_3d_distance(thumb_ip, points[2])

    def apply_temporal_smoothing(self, landmarks: List[Tuple[float, float, float]], hand_index: int = 0) -> List[Tuple[float, float, float]]:
        """
        Apply temporal smoothing to landmark positions.
        
        Args:
            landmarks: Current frame landmarks

        Returns:
            Smoothed landmark positions
        """
        if not landmarks:
            return landmarks

        # Ensure history list exists for this hand
        if hand_index not in self.landmark_history:
            self.landmark_history[hand_index] = []

        self.landmark_history[hand_index].append(landmarks)
        if len(self.landmark_history[hand_index]) > self.max_history:
            self.landmark_history[hand_index].pop(0)

        # Calculate smoothed positions per landmark index
        smoothed_landmarks = []
        for i in range(len(landmarks)):
            x = np.mean([frame[i][0] for frame in self.landmark_history[hand_index]])
            y = np.mean([frame[i][1] for frame in self.landmark_history[hand_index]])
            z = np.mean([frame[i][2] for frame in self.landmark_history[hand_index]])
            smoothed_landmarks.append((x, y, z))

        return smoothed_landmarks