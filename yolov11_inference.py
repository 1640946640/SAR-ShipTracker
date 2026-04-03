from ultralytics import YOLO
from PIL import Image
import os

# Load a trained YOLOv11 model
# Replace 'path/to/your/best.pt' with the actual path to your trained model weights
# The weights are typically saved in the 'runs/detect/yolov11_training/weights/' directory.
model = YOLO('runs/detect/exp11/weights/best.pt')

source = 'import_data/images/train/57.png'  # Example image (可改为相对路径或命令行参数)

# Perform inference
results = model(source)

# Process results
for r in results:
    im_array = r.plot(
        line_width=1,  # 边界框粗细（默认1，建议2-4）
        labels=False,  # 不显示类别标签
        conf=False,  # 不显示置信度分数
        font_size=1.0  # 如果显示标签，字体大小（可选）
    )  # plot a BGR numpy array of predictions
    im = Image.fromarray(im_array[..., ::-1])  # RGB PIL image
    
    # Display the image
    im.show()
    
    # Define the output directory
    output_dir = 'inference_results'
    os.makedirs(output_dir, exist_ok=True)
    
    # Save the image
    output_path = os.path.join(output_dir, os.path.basename(source))
    im.save(output_path) 

print(f"Inference results saved to {os.path.abspath(output_dir)}")
