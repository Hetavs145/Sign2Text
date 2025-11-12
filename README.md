# 🚀 ASL Alphabet Recognition System

A complete real-time American Sign Language (ASL) alphabet recognition system that translates hand gestures into text using computer vision and deep learning.

## ✨ Features

- **Real-time Recognition**: Live webcam-based ASL alphabet recognition
- **29 Classes**: Recognizes A-Z, space, delete, and nothing gestures
- **Transfer Learning**: Uses MobileNetV2 or ResNet18 for robust performance
- **Hand Detection**: MediaPipe-based hand tracking and cropping
- **Text Accumulation**: Smart text buffer with word formation
- **Text-to-Speech**: Optional TTS output for accessibility
- **Interactive UI**: Keyboard shortcuts for easy control

## 🏗️ Architecture

### Model Details
- **Framework**: PyTorch
- **Architecture**: Transfer learning with MobileNetV2 (default) or ResNet18
- **Input**: 64x64 RGB images
- **Output**: 29-class softmax predictions
- **Optimizer**: Adam (lr=0.001)
- **Loss**: CrossEntropyLoss
- **Training**: 10-15 epochs with data augmentation

### Components
- **Hand Detection**: MediaPipe for robust hand tracking
- **Image Preprocessing**: Real-time cropping and normalization
- **Text Processing**: Smart accumulation with confidence thresholds
- **Live Inference**: OpenCV-based webcam integration

## 📦 Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- Webcam

### Setup
1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd sign2text
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**:
   - Download the ASL Alphabet dataset from [Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
   - Extract it to the `alphabet dataset` directory
   - The structure should be:
     ```
     alphabet dataset/
     ├── asl_alphabet_train/
     │   └── asl_alphabet_train/
     │       ├── A/
     │       ├── B/
     │       ├── ...
     │       └── space/
     └── asl_alphabet_test/
         └── asl_alphabet_test/
             ├── A_test.jpg
             ├── B_test.jpg
             └── ...
     ```

## 🚀 Quick Start

### 1. Train the Model
```bash
# Basic training with default settings
python train.py

# Advanced training with custom parameters
python train.py --model mobilenet_v2 --epochs 15 --batch_size 32 --lr 0.001

# Train with ResNet18
python train.py --model resnet18 --epochs 12

# Train with test evaluation
python train.py --test
```

### 2. Run Live Inference
```bash
# Basic live inference
python app/live_inference.py --model models/best_model.pth

# With custom settings
python app/live_inference.py \
    --model models/best_model.pth \
    --confidence 0.8 \
    --hold_duration 1.5 \
    --tts

# Using ResNet18 model
python app/live_inference.py \
    --model models/best_model.pth \
    --model_name resnet18
```

### 3. Run Demo
```bash
# Interactive demo
python demo.py
```

## 🎮 Usage

### Live Recognition Controls
- **Show hand**: Hold your hand in front of the camera
- **Make gesture**: Form ASL alphabet signs
- **Hold gesture**: Keep the gesture for 1 second to add to text
- **Space**: Use space gesture to add spaces between words
- **Delete**: Use delete gesture to remove last character

### Keyboard Shortcuts
- **'r'**: Reset all text
- **'c'**: Clear current word
- **'s'**: Speak current text (if TTS enabled)
- **'h'**: Toggle TTS on/off
- **'q'**: Quit application

### Supported Gestures
- **Letters**: A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z
- **Special**: space, del (delete), nothing

## 📊 Training

### Dataset
- **Source**: [Kaggle ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- **Training samples**: 87,000 images (3,000 per class)
- **Test samples**: 29 images (1 per class)
- **Classes**: 29 (A-Z + space + delete + nothing)

### Data Augmentation
- Random rotation (±15°)
- Random horizontal flip (10% probability)
- Color jitter (brightness, contrast, saturation, hue)
- Normalization (ImageNet statistics)

### Training Process
1. **Data Loading**: Automatic train/validation split (80/20)
2. **Model Initialization**: Pre-trained backbone with custom classifier
3. **Training Loop**: Adam optimizer with learning rate scheduling
4. **Validation**: Per-epoch validation with best model saving
5. **Checkpointing**: Regular model checkpoints every 5 epochs

### Expected Performance
- **Training Accuracy**: 95%+ after 15 epochs
- **Validation Accuracy**: 90%+ on held-out data
- **Inference Speed**: 30+ FPS on modern hardware

## 🔧 Configuration

### Model Parameters
```python
# Model architecture
model_name = 'mobilenet_v2'  # or 'resnet18'
num_classes = 29
pretrained = True

# Training parameters
epochs = 15
batch_size = 32
learning_rate = 0.001
val_split = 0.2
```

### Inference Parameters
```python
# Confidence and timing
confidence_threshold = 0.7
hold_duration = 1.0  # seconds

# Hand detection
min_detection_confidence = 0.7
min_tracking_confidence = 0.5
```

## 📁 Project Structure

```
sign2text/
├── app/
│   ├── __init__.py
│   └── live_inference.py      # Main live inference application
├── utils/
│   ├── __init__.py
│   ├── dataset.py             # Dataset loading and preprocessing
│   ├── model.py               # Model architecture and utilities
│   ├── training.py            # Training functions and evaluation
│   ├── hand_detection.py      # MediaPipe hand detection
│   └── text_processor.py      # Text accumulation and TTS
├── models/                    # Trained model checkpoints
├── alphabet dataset/          # ASL Alphabet dataset
├── train.py                   # Training script
├── demo.py                    # Demo script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🐛 Troubleshooting

### Common Issues

1. **Camera not detected**:
   - Check camera permissions
   - Try different camera index: `--camera 1`
   - Ensure camera is not used by other applications

2. **Model not found**:
   - Train the model first: `python train.py`
   - Check model path in live inference command

3. **Poor recognition accuracy**:
   - Ensure good lighting
   - Keep hand centered in frame
   - Adjust confidence threshold: `--confidence 0.8`
   - Retrain with more epochs: `--epochs 20`

4. **CUDA out of memory**:
   - Reduce batch size: `--batch_size 16`
   - Use CPU: `--device cpu`

5. **TTS not working**:
   - Install system TTS drivers
   - Try different TTS engines
   - Check pyttsx3 installation

### Performance Optimization

1. **Faster inference**:
   - Use MobileNetV2 (faster than ResNet18)
   - Reduce input resolution
   - Use GPU acceleration

2. **Better accuracy**:
   - Increase training epochs
   - Use data augmentation
   - Fine-tune hyperparameters

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [Kaggle ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- [MediaPipe](https://mediapipe.dev/) for hand detection
- [PyTorch](https://pytorch.org/) for deep learning framework
- [OpenCV](https://opencv.org/) for computer vision

## 📞 Support

For questions, issues, or contributions, please:
1. Check the troubleshooting section
2. Search existing issues
3. Create a new issue with detailed description
4. Include system information and error logs

---

**Happy Signing! 🤟**
