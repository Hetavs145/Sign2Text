"""
Hand detection and preprocessing utilities using MediaPipe
"""
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image
import torch
from torchvision import transforms


class HandDetector:
    """Hand detection and preprocessing using MediaPipe"""
    
    def __init__(self, min_detection_confidence=0.7, min_tracking_confidence=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Image preprocessing transform
        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def detect_hand(self, image):
        """Detect hand landmarks in the image"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        return results
    
    def get_hand_bbox(self, landmarks, image_shape):
        """Get bounding box around hand landmarks"""
        if not landmarks:
            return None
        
        # Get landmark coordinates
        x_coords = [landmark.x for landmark in landmarks.landmark]
        y_coords = [landmark.y for landmark in landmarks.landmark]
        
        # Convert to pixel coordinates
        h, w = image_shape[:2]
        x_pixels = [int(x * w) for x in x_coords]
        y_pixels = [int(y * h) for y in y_coords]
        
        # Get bounding box with padding
        x_min, x_max = min(x_pixels), max(x_pixels)
        y_min, y_max = min(y_pixels), max(y_pixels)
        
        # Add padding (20% of the bounding box size)
        padding_x = int((x_max - x_min) * 0.2)
        padding_y = int((y_max - y_min) * 0.2)
        
        x_min = max(0, x_min - padding_x)
        y_min = max(0, y_min - padding_y)
        x_max = min(w, x_max + padding_x)
        y_max = min(h, y_max + padding_y)
        
        return (x_min, y_min, x_max, y_max)
    
    def crop_hand_region(self, image, bbox):
        """Crop hand region from image"""
        if bbox is None:
            return None
        
        x_min, y_min, x_max, y_max = bbox
        cropped = image[y_min:y_max, x_min:x_max]
        
        # Ensure we have a valid crop
        if cropped.size == 0:
            return None
        
        return cropped
    
    def preprocess_for_model(self, cropped_image):
        """Preprocess cropped hand image for model inference"""
        if cropped_image is None:
            return None
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(rgb_image)
        
        # Apply transforms
        tensor_image = self.transform(pil_image)
        
        # Add batch dimension
        tensor_image = tensor_image.unsqueeze(0)
        
        return tensor_image
    
    def draw_hand_landmarks(self, image, landmarks):
        """Draw hand landmarks on the image"""
        if landmarks:
            self.mp_drawing.draw_landmarks(
                image, landmarks, self.mp_hands.HAND_CONNECTIONS)
        return image
    
    def draw_bbox(self, image, bbox, color=(0, 255, 0), thickness=2):
        """Draw bounding box on the image"""
        if bbox is None:
            return image
        
        x_min, y_min, x_max, y_max = bbox
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, thickness)
        return image
    
    def process_frame(self, image):
        """Process a single frame: detect hand, crop, and preprocess"""
        # Detect hand
        results = self.detect_hand(image)
        
        if results.multi_hand_landmarks:
            # Get first hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Get bounding box
            bbox = self.get_hand_bbox(hand_landmarks, image.shape)
            
            # Crop hand region
            cropped = self.crop_hand_region(image, bbox)
            
            # Preprocess for model
            processed = self.preprocess_for_model(cropped)
            
            return {
                'landmarks': hand_landmarks,
                'bbox': bbox,
                'cropped': cropped,
                'processed': processed,
                'has_hand': True
            }
        else:
            return {
                'landmarks': None,
                'bbox': None,
                'cropped': None,
                'processed': None,
                'has_hand': False
            }


def create_hand_detector(min_detection_confidence=0.7, min_tracking_confidence=0.5):
    """Create and return a HandDetector instance"""
    return HandDetector(min_detection_confidence, min_tracking_confidence)
