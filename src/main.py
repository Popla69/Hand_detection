import cv2
import time
from hand_tracking.hand_detector import HandDetector
from hand_tracking.hand_visualizer import HandVisualizer
from hand_tracking.utils import FPSCounter, calculate_finger_angles, detect_gesture

def main():
    # Initialize capture
    cap = cv2.VideoCapture(0)
    
    # Set camera properties for higher FPS
    cap.set(cv2.CAP_PROP_FPS, 60)  # Request 60 FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Lower resolution for better performance
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # Use MJPG format for better performance
    
    # Initialize detector and visualizer
    detector = HandDetector(
        static_mode=False,
        max_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    visualizer = HandVisualizer()
    fps_counter = FPSCounter()
    
    # Visualization flag
    show_visualization = True
    
    while True:
        # Read frame
        success, frame = cap.read()
        if not success:
            print("Failed to grab frame")
            break
            
        # Find hands
        frame, hands = detector.find_hands(frame)
        
        # Process each detected hand
        for hand in hands:
            landmarks = hand.get('landmarks')
            handedness = hand.get('handedness')
            hand_index = hand.get('hand_index', 0)

            # Apply temporal smoothing per-hand
            smoothed_landmarks = detector.apply_temporal_smoothing(landmarks, hand_index=hand_index)

            # Count fingers (pass the whole hand dict for context)
            finger_count = detector.count_fingers({'landmarks': smoothed_landmarks, 'handedness': handedness, 'hand_index': hand_index})

            # Calculate finger angles for gesture recognition
            angles = calculate_finger_angles(smoothed_landmarks)

            # Detect gestures
            gesture = detect_gesture(finger_count, angles)

            # Visualization
            if show_visualization:
                frame = visualizer.draw_landmarks(frame, smoothed_landmarks, finger_count)
                frame = visualizer.draw_hand_box(frame, smoothed_landmarks)

                # Draw debug info for each finger
                finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
                finger_tips = [4, 8, 12, 16, 20]  # Landmark indices for fingertips
                finger_pips = [3, 6, 10, 14, 18]  # Landmark indices for PIP joints
                
                height, width = frame.shape[:2]
                for i, (name, tip_idx, pip_idx) in enumerate(zip(finger_names, finger_tips, finger_pips)):
                    if tip_idx < len(smoothed_landmarks) and pip_idx < len(smoothed_landmarks):
                        tip = smoothed_landmarks[tip_idx]
                        pip = smoothed_landmarks[pip_idx]
                        
                        # Convert normalized coordinates to pixel coordinates
                        tip_px = (int(tip[0] * width), int(tip[1] * height))
                        pip_px = (int(pip[0] * width), int(pip[1] * height))
                        
                        # Check if finger is open
                        if name == 'Thumb':
                            # Use x-coordinate check for thumb based on handedness
                            handedness = hand.get('handedness')
                            if handedness == 'Right':
                                is_open = tip[0] < pip[0]  # Right hand thumb extends to the left
                            elif handedness == 'Left':
                                is_open = tip[0] > pip[0]  # Left hand thumb extends to the right
                            else:
                                is_open = False
                        else:
                            # Use height check for other fingers
                            is_open = tip[1] < pip[1] - 0.02
                        status = 'OPEN' if is_open else 'CLOSED'
                        color = (0, 255, 0) if is_open else (0, 0, 255)
                        
                        # Draw status text
                        text_x = 10
                        text_y = 150 + i * 30
                        cv2.putText(frame, f'{name}: {status}', (text_x, text_y),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        
                        # Draw line between PIP and tip for visualization
                        cv2.line(frame, tip_px, pip_px, color, 2)

                # Draw gesture if detected
                if gesture:
                    cv2.putText(frame, f'Gesture: {gesture}', (10, 110),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Update and show FPS
        fps = fps_counter.update()
        frame = visualizer.add_fps_counter(frame, fps)
        
        # Show frame
        cv2.imshow('Hand Tracking', frame)
        
        # Handle key events
        key = cv2.waitKey(1)
        if key == ord('q'):  # Quit
            break
        elif key == ord('v'):  # Toggle visualization
            show_visualization = not show_visualization

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()