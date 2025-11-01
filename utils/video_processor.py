import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from config import Config

class VideoProcessor:
    def __init__(self, model):
        self.model = model
        self.device = Config.DEVICE
        
        # Трансформации для изображения
        self.transform = transforms.Compose([
            transforms.Resize(Config.TARGET_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
    def preprocess_frame(self, frame):
        """Предобработка кадра"""
        # Конвертация BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Конвертация в PIL Image
        pil_image = Image.fromarray(frame_rgb)
        
        # Применение трансформаций
        input_tensor = self.transform(pil_image)
        input_batch = input_tensor.unsqueeze(0)
        
        return input_batch.to(self.device)
    
    def sliding_window_detection(self, frame, window_size=(300, 300), stride=150):
        """Детекция с использованием скользящего окна"""
        height, width = frame.shape[:2]
        detections = []
        
        for y in range(0, height - window_size[1], stride):
            for x in range(0, width - window_size[0], stride):
                # Вырезаем окно
                window = frame[y:y + window_size[1], x:x + window_size[0]]
                
                # Предобработка и классификация
                input_batch = self.preprocess_frame(window)
                
                with torch.no_grad():
                    output = self.model(input_batch)
                    probabilities = torch.nn.functional.softmax(output[0], dim=0)
                    confidence, class_id = torch.max(probabilities, 0)
                
                # Фильтрация по уверенности
                if confidence > Config.CONFIDENCE_THRESHOLD and class_id > 0:  # class_id > 0 - не фон
                    detection = {
                        'bbox': (x, y, x + window_size[0], y + window_size[1]),
                        'confidence': confidence.item(),
                        'class_id': class_id.item(),
                        'class_name': Config.CLASS_NAMES[class_id.item()]
                    }
                    detections.append(detection)
        
        return detections
    
    def process_frame(self, frame):
        """Обработка одного кадра"""
        # Полноразмерная классификация
        input_batch = self.preprocess_frame(frame)
        
        with torch.no_grad():
            output = self.model(input_batch)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            confidence, class_id = torch.max(probabilities, 0)
        
        # Для демонстрации используем простой подход
        # В реальном проекте лучше использовать YOLO или Faster R-CNN
        detections = self.sliding_window_detection(frame)
        
        return detections, class_id.item(), confidence.item()
    
    def draw_detections(self, frame, detections):
        """Отрисовка bounding boxes на кадре"""
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            color = Config.CLASS_COLORS.get(class_name, (255, 255, 255))
            
            # Рисуем bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Добавляем подпись
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def process_video(self, input_path, output_path=None):
        """Обработка всего видео"""
        cap = cv2.VideoCapture(input_path)
        
        if not cap.isOpened():
            raise ValueError(f"Не удалось открыть видео: {input_path}")
        
        # Получаем параметры видео
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Настройка выходного видео
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, 
                                 (Config.VIDEO_WIDTH, Config.VIDEO_HEIGHT))
        
        frame_count = 0
        print(f"Начата обработка видео: {total_frames} кадров")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Обработка кадра
            detections, main_class, main_confidence = self.process_frame(frame)
            
            # Отрисовка детекций
            frame_with_boxes = self.draw_detections(frame.copy(), detections)
            
            # Добавляем информацию о основном классе
            cv2.putText(frame_with_boxes, 
                       f"Main: {Config.CLASS_NAMES[main_class]} ({main_confidence:.2f})", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Сохранение или отображение
            if output_path:
                out.write(frame_with_boxes)
            else:
                cv2.imshow('Object Detection', frame_with_boxes)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            frame_count += 1
            if frame_count % 10 == 0:
                print(f"Обработано кадров: {frame_count}/{total_frames}")
        
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"Обработка завершена. Обработано кадров: {frame_count}")