"""
CNN model architecture for ASL Alphabet recognition
"""
import torch
import torch.nn as nn
import torchvision.models as models


class ASLClassifier(nn.Module):
    """ASL Alphabet Classifier using transfer learning"""
    
    def __init__(self, num_classes=29, pretrained=True, model_name='mobilenet_v2'):
        super(ASLClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        
        if model_name == 'mobilenet_v2':
            self.backbone = models.mobilenet_v2(pretrained=pretrained)
            # Replace the classifier
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(self.backbone.last_channel, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(512, num_classes)
            )
        elif model_name == 'resnet18':
            self.backbone = models.resnet18(pretrained=pretrained)
            # Replace the final layer
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(self.backbone.fc.in_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(512, num_classes)
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")
    
    def forward(self, x):
        return self.backbone(x)
    
    def freeze_backbone(self):
        """Freeze backbone parameters for fine-tuning"""
        if self.model_name == 'mobilenet_v2':
            for param in self.backbone.features.parameters():
                param.requires_grad = False
        elif self.model_name == 'resnet18':
            for param in self.backbone.parameters():
                if param.requires_grad:
                    param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze all parameters"""
        for param in self.backbone.parameters():
            param.requires_grad = True


def create_model(num_classes=29, model_name='mobilenet_v2', pretrained=True):
    """Create and return the ASL classifier model"""
    model = ASLClassifier(num_classes=num_classes, model_name=model_name, pretrained=pretrained)
    return model


def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model, filepath, epoch, optimizer, loss, accuracy):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
    }, filepath)


def load_model(filepath, model, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['loss'], checkpoint['accuracy']
