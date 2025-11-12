"""
Live ASL Alphabet recognition using webcam
"""
import cv2
import torch
import numpy as np
import argparse
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from utils.model import create_model
from utils.hand_detection import create_hand_detector
from utils.text_processor import create_text_processor


class ASLRecognitionApp:
    """Main application class for live ASL recognition"""
    
    def __init__(self, model_path, model_name='mobilenet_v2', device='auto', 
                 confidence_threshold=0.7, hold_duration=1.0, enable_tts=False):
        
        # Set device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = self._load_model(model_path, model_name)
        self.model.eval()
        
        # Initialize components
        self.hand_detector = create_hand_detector()
        self.text_processor = create_text_processor(
            confidence_threshold=confidence_threshold,
            hold_duration=hold_duration,
            enable_tts=enable_tts
        )
        
        # Class names
        self.classes = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            'del', 'nothing', 'space'
        ]
        
        # UI settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.thickness = 2
        
        # Colors (BGR)
        self.colors = {
            'white': (255, 255, 255),
            'green': (0, 255, 0),
            'red': (0, 0, 255),
            'blue': (255, 0, 0),
            'yellow': (0, 255, 255),
            'black': (0, 0, 0)
        }
    
    def _load_model(self, model_path, model_name):
        """Load the trained model"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Create model
        model = create_model(num_classes=29, model_name=model_name, pretrained=False)
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model = model.to(self.device)
        print(f"Model loaded from: {model_path}")
        
        return model
    
    def _predict_letter(self, processed_image):
        """Predict letter from processed image"""
        if processed_image is None:
            return None, 0.0
        
        with torch.no_grad():
            processed_image = processed_image.to(self.device)
            outputs = self.model(processed_image)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            predicted_class = self.classes[predicted.item()]
            confidence_score = confidence.item()
            
            return predicted_class, confidence_score
    
    def _draw_ui(self, frame, prediction_info, hand_info):
        """Draw UI elements on the frame"""
        h, w = frame.shape[:2]
        
        # Draw hand bounding box
        if hand_info['has_hand'] and hand_info['bbox']:
            frame = self.hand_detector.draw_bbox(frame, hand_info['bbox'], self.colors['green'])
        
        # Draw hand landmarks
        if hand_info['has_hand'] and hand_info['landmarks']:
            frame = self.hand_detector.draw_hand_landmarks(frame, hand_info['landmarks'])
        
        # Create info panel
        panel_height = 200
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        
        # Current prediction
        if prediction_info['has_hand']:
            pred_text = f"Prediction: {prediction_info['last_prediction']}"
            conf_text = f"Confidence: {prediction_info['last_confidence']:.2f}"
            
            cv2.putText(panel, pred_text, (10, 30), self.font, self.font_scale, 
                       self.colors['white'], self.thickness)
            cv2.putText(panel, conf_text, (10, 60), self.font, self.font_scale, 
                       self.colors['white'], self.thickness)
        else:
            cv2.putText(panel, "No hand detected", (10, 30), self.font, self.font_scale, 
                       self.colors['red'], self.thickness)
        
        # Current word
        word_text = f"Current word: {prediction_info['current_word']}"
        cv2.putText(panel, word_text, (10, 90), self.font, self.font_scale, 
                   self.colors['yellow'], self.thickness)
        
        # Full text
        full_text = f"Text: {prediction_info['full_text']}"
        cv2.putText(panel, full_text, (10, 120), self.font, self.font_scale, 
                   self.colors['white'], self.thickness)
        
        # Instructions
        instructions = [
            "Press 'r' to reset text",
            "Press 'c' to clear current word", 
            "Press 's' to speak text",
            "Press 'q' to quit"
        ]
        
        for i, instruction in enumerate(instructions):
            y_pos = 150 + i * 20
            cv2.putText(panel, instruction, (10, y_pos), self.font, 0.5, 
                       self.colors['blue'], 1)
        
        # Combine frame and panel
        combined = np.vstack([frame, panel])
        
        return combined
    
    def run(self, camera_index=0):
        """Run the live recognition application"""
        # Initialize camera
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_index}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Starting ASL Recognition App...")
        print("Press 'q' to quit, 'r' to reset, 'c' to clear word, 's' to speak")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame for hand detection
                hand_info = self.hand_detector.process_frame(frame)
                
                # Predict letter if hand is detected
                if hand_info['has_hand'] and hand_info['processed'] is not None:
                    prediction, confidence = self._predict_letter(hand_info['processed'])
                    
                    if prediction:
                        # Process prediction through text processor
                        self.text_processor.process_prediction(prediction, confidence)
                else:
                    # Reset prediction when no hand is detected
                    self.text_processor.last_prediction = None
                
                # Get current prediction info
                prediction_info = self.text_processor.get_prediction_info()
                
                # Draw UI
                display_frame = self._draw_ui(frame, prediction_info, hand_info)
                
                # Show frame
                cv2.imshow('ASL Recognition', display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.text_processor.clear_text()
                    print("Text reset")
                elif key == ord('c'):
                    self.text_processor.clear_word()
                    print("Current word cleared")
                elif key == ord('s'):
                    text_to_speak = self.text_processor.get_current_text()
                    if text_to_speak.strip():
                        print(f"Speaking: {text_to_speak}")
                        self.text_processor.speak_text(text_to_speak)
                    else:
                        print("No text to speak")
                elif key == ord('h'):
                    # Toggle TTS
                    if self.text_processor.tts_enabled:
                        self.text_processor.disable_tts()
                        print("TTS disabled")
                    else:
                        self.text_processor.enable_tts()
                        print("TTS enabled")
        
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            cv2.destroyAllWindows()
            print("Application closed")


def main():
    parser = argparse.ArgumentParser(description='Live ASL Alphabet Recognition')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to the trained model file')
    parser.add_argument('--model_name', type=str, default='mobilenet_v2',
                       choices=['mobilenet_v2', 'resnet18'],
                       help='Model architecture used')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (cuda/cpu/auto)')
    parser.add_argument('--confidence', type=float, default=0.7,
                       help='Confidence threshold for predictions')
    parser.add_argument('--hold_duration', type=float, default=1.0,
                       help='Duration to hold prediction before adding to text')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index to use')
    parser.add_argument('--tts', action='store_true',
                       help='Enable text-to-speech')
    
    args = parser.parse_args()
    
    try:
        app = ASLRecognitionApp(
            model_path=args.model,
            model_name=args.model_name,
            device=args.device,
            confidence_threshold=args.confidence,
            hold_duration=args.hold_duration,
            enable_tts=args.tts
        )
        
        app.run(camera_index=args.camera)
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
