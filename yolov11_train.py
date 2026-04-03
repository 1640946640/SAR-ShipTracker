from ultralytics import YOLO

# Load a YOLOv11 model
# You can choose from yolov11n, yolov11s, yolov11m, yolov11l, yolov11x
model = YOLO('yolo11n.pt')  # Load a pretrained model (recommended for training)
# model = YOLO('yolov11n.yaml')  # Load a model from scratch

# Train the model
if __name__ == '__main__':
    results = model.train(
        data='data.yaml',      # Path to your dataset config file
        epochs=100,              # Number of training epochs
        imgsz=640,               # Image size for training
        batch=32,                # Batch size
        name='exp',  # Name for the training run
        workers=0
    )

