"""
Text processing and accumulation utilities for ASL recognition
"""
import time
from collections import deque
import pyttsx3


class TextProcessor:
    """Handles text accumulation and processing from ASL predictions"""
    
    def __init__(self, confidence_threshold=0.7, hold_duration=1.0, max_history=50):
        self.confidence_threshold = confidence_threshold
        self.hold_duration = hold_duration  # seconds to hold a prediction before adding
        self.max_history = max_history
        
        # Text buffer
        self.text_buffer = ""
        self.current_word = ""
        self.prediction_history = deque(maxlen=max_history)
        
        # Timing
        self.last_prediction_time = 0
        self.last_prediction = None
        self.last_confidence = 0
        
        # TTS engine (optional)
        self.tts_engine = None
        self.tts_enabled = False
        
        # Class mapping
        self.classes = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
            'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
            'del', 'nothing', 'space'
        ]
    
    def enable_tts(self):
        """Enable text-to-speech functionality"""
        try:
            self.tts_engine = pyttsx3.init()
            self.tts_enabled = True
            print("Text-to-speech enabled")
        except Exception as e:
            print(f"Failed to initialize TTS: {e}")
            self.tts_enabled = False
    
    def disable_tts(self):
        """Disable text-to-speech functionality"""
        self.tts_enabled = False
        self.tts_engine = None
    
    def speak_text(self, text):
        """Speak the given text using TTS"""
        if self.tts_enabled and self.tts_engine and text.strip():
            try:
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            except Exception as e:
                print(f"TTS error: {e}")
    
    def process_prediction(self, prediction, confidence):
        """Process a new prediction from the model"""
        current_time = time.time()
        
        # Only process if confidence is above threshold
        if confidence < self.confidence_threshold:
            return self.get_current_text()
        
        # Check if this is a new prediction or the same as before
        if prediction == self.last_prediction:
            # Same prediction - check if we've held it long enough
            if current_time - self.last_prediction_time >= self.hold_duration:
                # Add to text buffer
                self._add_prediction_to_buffer(prediction)
                self.last_prediction_time = current_time  # Reset timer
        else:
            # New prediction - reset timer
            self.last_prediction = prediction
            self.last_confidence = confidence
            self.last_prediction_time = current_time
        
        return self.get_current_text()
    
    def _add_prediction_to_buffer(self, prediction):
        """Add a prediction to the text buffer"""
        if prediction == 'nothing':
            return  # Don't add "nothing" to text
        
        if prediction == 'space':
            # Add space and complete current word
            if self.current_word:
                self.text_buffer += self.current_word + " "
                self.current_word = ""
        elif prediction == 'del':
            # Delete last character
            if self.current_word:
                self.current_word = self.current_word[:-1]
            elif self.text_buffer and self.text_buffer[-1] != ' ':
                # Remove last character from text buffer
                self.text_buffer = self.text_buffer[:-1]
        else:
            # Add letter to current word
            self.current_word += prediction
        
        # Add to history
        self.prediction_history.append({
            'prediction': prediction,
            'timestamp': time.time(),
            'word': self.current_word,
            'buffer': self.text_buffer
        })
    
    def get_current_text(self):
        """Get the current accumulated text"""
        return self.text_buffer + self.current_word
    
    def get_current_word(self):
        """Get the current word being formed"""
        return self.current_word
    
    def get_prediction_info(self):
        """Get information about the current prediction"""
        return {
            'last_prediction': self.last_prediction,
            'last_confidence': self.last_confidence,
            'current_word': self.current_word,
            'full_text': self.get_current_text(),
            'has_hand': self.last_prediction is not None
        }
    
    def clear_text(self):
        """Clear all text buffers"""
        self.text_buffer = ""
        self.current_word = ""
        self.prediction_history.clear()
        self.last_prediction = None
        self.last_confidence = 0
        self.last_prediction_time = 0
    
    def clear_word(self):
        """Clear only the current word"""
        self.current_word = ""
    
    def get_history(self, limit=10):
        """Get recent prediction history"""
        return list(self.prediction_history)[-limit:]
    
    def set_confidence_threshold(self, threshold):
        """Set the confidence threshold for predictions"""
        self.confidence_threshold = max(0.0, min(1.0, threshold))
    
    def set_hold_duration(self, duration):
        """Set the hold duration for predictions"""
        self.hold_duration = max(0.1, duration)
    
    def get_stats(self):
        """Get statistics about the text processor"""
        return {
            'confidence_threshold': self.confidence_threshold,
            'hold_duration': self.hold_duration,
            'text_length': len(self.get_current_text()),
            'word_count': len(self.text_buffer.split()),
            'history_size': len(self.prediction_history),
            'tts_enabled': self.tts_enabled
        }


def create_text_processor(confidence_threshold=0.7, hold_duration=1.0, enable_tts=False):
    """Create and return a TextProcessor instance"""
    processor = TextProcessor(confidence_threshold, hold_duration)
    if enable_tts:
        processor.enable_tts()
    return processor
