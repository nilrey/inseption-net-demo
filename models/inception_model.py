import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.ops import MultiScaleRoIAlign
import torch.nn.functional as F
from config import Config

class InceptionDetectionModel(nn.Module):
    def __init__(self, num_classes=Config.NUM_CLASSES):
        super(InceptionDetectionModel, self).__init__()
        
        # Загрузка предобученной InceptionNet
        inception = models.inception_v3(pretrained=True, aux_logits=False)
        
        # Используем features до AvgPool
        self.features = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(kernel_size=3, stride=2),
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e,
            inception.Mixed_7a,
            inception.Mixed_7b,
            inception.Mixed_7c,
        )
        
        # ROI pooling
        self.roi_pool = MultiScaleRoIAlign(
            featmap_names=['0'], output_size=7, sampling_ratio=2
        )
        
        # Классификатор
        self.classifier = nn.Sequential(
            nn.Linear(2048 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
        # Регрессор для bounding boxes
        self.bbox_regressor = nn.Sequential(
            nn.Linear(2048 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes * 4)  # 4 координаты для каждого класса
        )
        
    def forward(self, images, targets=None):
        features = self.features(images)
        return features

class SimpleInceptionDetector(nn.Module):
    """Упрощенная версия для детекции объектов"""
    def __init__(self, num_classes=Config.NUM_CLASSES):
        super(SimpleInceptionDetector, self).__init__()
        
        # Загрузка предобученной InceptionNet
        self.inception = models.inception_v3(pretrained=True, aux_logits=False)
        
        # Замена классификатора
        in_features = self.inception.fc.in_features
        self.inception.fc = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.inception(x)

def load_model(model_path=None):
    """Загрузка модели"""
    model = SimpleInceptionDetector()
    
    if model_path and torch.cuda.is_available():
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
    elif model_path:
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(Config.DEVICE)
    model.eval()
    return model

def save_model(model, optimizer, epoch, loss, path):
    """Сохранение модели"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }, path)