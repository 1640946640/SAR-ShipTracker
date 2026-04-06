import os
import argparse
import cv2
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="SAR-YOLO 船体单帧检测脚本 (无追踪功能)")
    parser.add_argument(
        "--weights", 
        type=str, 
        default="best.pt", 
        help="YOLO 模型权重文件路径 (例如: runs/detect/sar_full_temporal_innovation_train4/weights/best.pt)"
    )
    parser.add_argument(
        "--source", 
        type=str, 
        default="sar_yolo_data/images/train/ship0101002.jpg", 
        help="输入图像文件或文件夹路径"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="output/detection_results", 
        help="检测结果保存的目录"
    )
    parser.add_argument(
        "--conf", 
        type=float, 
        default=0.25, 
        help="检测置信度阈值 (默认 0.25)"
    )
    parser.add_argument(
        "--iou", 
        type=float, 
        default=0.45, 
        help="NMS IoU 阈值 (默认 0.45)"
    )
    parser.add_argument(
        "--save-txt", 
        action="store_true", 
        help="是否保存检测结果为 txt 格式 (YOLO格式)"
    )
    parser.add_argument(
        "--line-width", 
        type=int, 
        default=2, 
        help="检测框的线条粗细"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 检查权重是否存在
    if not os.path.exists(args.weights):
        # 尝试一些常见的默认路径
        common_paths = [
            "runs/detect/sar_full_temporal_innovation_train4/weights/best.pt",
            "runs/detect/sar_full_temporal_innovation_train3/weights/best.pt",
            "runs/detect/sar_full_temporal_innovation_train/weights/best.pt"
        ]
        found = False
        for p in common_paths:
            if os.path.exists(p):
                args.weights = p
                found = True
                break
        
        if not found:
            print(f"[错误] 找不到权重文件: {args.weights}")
            print(f"请使用 --weights 参数指定正确的模型路径，例如:")
            print(f"python detect_ship.py --weights runs/detect/.../best.pt --source your_image.jpg")
            return
            
    print(f"加载模型权重: {args.weights}")
    model = YOLO(args.weights)
    
    os.makedirs(args.output, exist_ok=True)
    
    print(f"开始检测: {args.source}")
    print(f"置信度阈值: {args.conf}, IoU阈值: {args.iou}")
    
    # 运行预测
    results = model.predict(
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        save=True,               # 保存带框的图片
        save_txt=args.save_txt,  # 根据参数决定是否保存txt
        project=args.output,     # 结果保存的项目目录
        name="predict",          # 结果保存的子目录 (最终路径: output/detection_results/predict)
        exist_ok=True,           # 覆盖已存在的目录
        line_width=args.line_width
    )
    
    print(f"\n检测完成！")
    print(f"检测结果已保存在: {os.path.join(args.output, 'predict')}")
    
    # 打印检测统计信息
    for i, result in enumerate(results):
        img_path = result.path
        boxes = result.boxes
        print(f"[{i+1}/{len(results)}] 图像: {os.path.basename(img_path)} | 检出船只数量: {len(boxes)}")

if __name__ == "__main__":
    main()
