import torch

# Конфигурация проекта
class Config:
    # Пути
    MODEL_SAVE_PATH = "models/inception_people_cars.pth"
    
    # Параметры видео
    VIDEO_WIDTH = 1888
    VIDEO_HEIGHT = 1142
    TARGET_SIZE = (299, 299)  # InceptionNet ожидает 299x299
    
    # Параметры модели
    NUM_CLASSES = 3  # фон, человек, машина
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Параметры детекции
    CONFIDENCE_THRESHOLD = 0.7
    NMS_THRESHOLD = 0.4
    
    # Цвета для bounding boxes
    CLASS_COLORS = {
        'person': (0, 255, 0),    # Зеленый
        'car': (255, 0, 0),       # Красный
        'background': (0, 0, 255) # Синий
    }
    
    CLASS_NAMES = ['background', 'person', 'car']