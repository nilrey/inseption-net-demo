import argparse
import os
from models.inception_model import load_model, SimpleInceptionDetector
from utils.video_processor import VideoProcessor
from config import Config

def main():
    parser = argparse.ArgumentParser(description='Object Detection with InceptionNet')
    parser.add_argument('--input', type=str, required=True, help='Input video path')
    parser.add_argument('--output', type=str, help='Output video path')
    parser.add_argument('--model', type=str, default=Config.MODEL_SAVE_PATH, help='Model path')
    
    args = parser.parse_args()
    
    # Проверка существования входного файла
    if not os.path.exists(args.input):
        print(f"Ошибка: Входной файл {args.input} не существует")
        return
    
    # Загрузка модели
    print("Загрузка модели...")
    if os.path.exists(args.model):
        model = load_model(args.model)
        print("Модель загружена из файла")
    else:
        model = SimpleInceptionDetector()
        model.to(Config.DEVICE)
        model.eval()
        print("Используется предобученная модель (без тонкой настройки)")
    
    # Обработка видео
    processor = VideoProcessor(model)
    
    try:
        processor.process_video(args.input, args.output)
        print("Обработка завершена успешно!")
    except Exception as e:
        print(f"Ошибка при обработке видео: {e}")

if __name__ == "__main__":
    main()