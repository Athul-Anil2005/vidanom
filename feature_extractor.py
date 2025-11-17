import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

class FeatureExtractor:
    def __init__(self):
        # Load pretrained ResNet50
        self.model = models.resnet50(pretrained=True)
        # Remove final classification layer to get features
        self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
        self.model.eval()  # Set to evaluation mode
        
        # Image preprocessing (required for ResNet)
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_features(self, image_path):
        """Extract 2048-dim feature vector from image"""
        img = Image.open(image_path).convert('RGB')
        img_tensor = self.transform(img).unsqueeze(0)  # Add batch dimension
        
        with torch.no_grad():  # Don't compute gradients (faster)
            features = self.model(img_tensor)
        
        # Flatten to 1D vector
        features = features.squeeze().numpy()
        return features

# Test
if __name__ == "__main__":
    extractor = FeatureExtractor()
    features = extractor.extract_features("frames/frame_00000.jpg")
    print(f"Feature vector shape: {features.shape}")  # Should be (2048,)
    print(f"Sample values: {features[:5]}")
