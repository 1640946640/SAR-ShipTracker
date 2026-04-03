from ultralytics import YOLO
from PIL import Image
import os
import cv2

# 加载模型 (修改为最新的权重路径)
model = YOLO('runs/detect/sar_full_temporal_innovation_train4/weights/best.pt')

source = 'import_data/images/train/57.png'  # Example image (可改为相对路径或命令行参数)

# 执行推理
results = model(source)

# 处理结果
for r in results:
    # 使用YOLO绘制边界框
    im_array = r.plot(line_width=1, labels=False, conf=False)
    img = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR) 

    # 添加小标记
    if r.boxes is not None:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.circle(img, ((x1 + x2) // 2, y1), 2, (0, 0, 255), -1)

    # 保存结果
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(img_rgb)
    im.show()

    output_dir = os.path.join('output', 'hesd_results')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, os.path.basename(source))
    im.save(output_path)

print(f"结果已保存: {output_path}")