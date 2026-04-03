"""
SAR船只检测器 - 使用训练好的模型检测图像中的船只
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np

# 颜色配置
COLORS = {
    'ship': (0, 255, 0),      # 绿色 - 船只
    'text': (255, 255, 255),  # 白色 - 文字
    'bg': (0, 0, 255)         # 红色背景 - 边框
}


def draw_detections(img, results, save_path=None):
    """在图像上绘制检测结果"""
    if isinstance(img, Image.Image):
        img = np.array(img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    ships_count = 0
    
    if results[0].boxes is not None:
        ships_count = len(results[0].boxes)
        
        for box in results[0].boxes:
            # 获取边界框坐标
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            
            # 获取置信度
            conf = float(box.conf[0].cpu().numpy())
            
            # 绘制边界框
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORS['ship'], 2)
            
            # 计算面积
            area = (x2 - x1) * (y2 - y1)
            
            # 绘制标签
            label = f"Ship: {conf:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            
            # 标签背景
            cv2.rectangle(img, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), COLORS['ship'], -1)
            
            # 标签文字
            cv2.putText(img, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text'], 2)
            
            # 显示面积信息
            if area < 100:
                size_label = f"Small: {area:.0f}px"
                cv2.putText(img, size_label, (x1, y2 + 15), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # 添加标题
    cv2.putText(img, f"SAR Ship Detection | Ships: {ships_count}", (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # 保存结果
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, img)
        print(f"结果已保存: {save_path}")
    
    return img, ships_count


def detect_ship(image_path, weights_path="runs/detect/sar_full_temporal_innovation_train4/weights/best.pt", 
                conf_thres=0.10, save_result=True):
    """
    对单张图像进行船只检测
    
    Args:
        image_path: 输入图像路径
        weights_path: 模型权重路径
        conf_thres: 置信度阈值
        save_result: 是否保存结果
    
    Returns:
        检测结果对象
    """
    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"❌ 错误: 图像文件不存在: {image_path}")
        return None
    
    if not os.path.exists(weights_path):
        print(f"❌ 错误: 模型权重不存在: {weights_path}")
        return None
    
    # 加载模型
    print("=" * 60)
    print("SAR Ship Detection")
    print("=" * 60)
    print(f"Image: {image_path}")
    print(f"Weights: {weights_path}")
    print(f"Confidence threshold: {conf_thres}")
    print("=" * 60)
    
    model = YOLO(weights_path)
    
    # 执行推理
    results = model(image_path, conf=conf_thres, verbose=False)
    
    # 处理结果
    r = results[0]
    
    print(f"\n检测结果:")
    print("-" * 40)
    
    if r.boxes is None or len(r.boxes) == 0:
        print("❌ 未检测到任何船只")
    else:
        ships = []
        for i, box in enumerate(r.boxes):
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            area = (x2 - x1) * (y2 - y1)
            
            ships.append({
                'id': i + 1,
                'bbox': [x1, y1, x2, y2],
                'confidence': conf,
                'area': area,
                'center': ((x1 + x2) // 2, (y1 + y2) // 2)
            })
            
            size_type = "小目标" if area < 100 else ("中目标" if area < 500 else "大目标")
            print(f"  🚢 Ship {i+1}: conf={conf:.4f}, area={area:.0f}px ({size_type})")
            print(f"      位置: [{x1}, {y1}, {x2}, {y2}]")
            print(f"      中心: {ships[-1]['center']}")
        
        print("-" * 40)
        print(f"✅ 共检测到 {len(ships)} 艘船只")
        
        # 统计信息
        small = sum(1 for s in ships if s['area'] < 100)
        medium = sum(1 for s in ships if 100 <= s['area'] < 500)
        large = sum(1 for s in ships if s['area'] >= 500)
        print(f"   小目标(area<100): {small}")
        print(f"   中目标(100≤area<500): {medium}")
        print(f"   大目标(area≥500): {large}")
    
    # 绘制并保存结果
    if save_result:
        save_path = os.path.join("output", "detection_results", f"det_{os.path.basename(image_path)}")
        img_with_detections, count = draw_detections(Image.open(image_path), results, save_path)
        
        # 同时保存原图对比
        comparison_path = os.path.join("output", "detection_results", f"comparison_{os.path.basename(image_path)}")
        create_comparison_image(image_path, results, comparison_path)
    
    print("=" * 60)
    
    return results


def create_comparison_image(image_path, results, save_path):
    """创建原图与检测结果的对比图"""
    original = cv2.imread(image_path)
    if original is None:
        original = np.array(Image.open(image_path))
        original = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    
    # 复制原图用于绘制
    annotated = original.copy()
    
    # 绘制检测框
    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0].cpu().numpy())
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{conf:.2f}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # 创建对比图
    h, w = original.shape[:2]
    comparison = np.zeros((h, w * 2 + 20, 3), dtype=np.uint8)
    comparison[:h, :w] = original
    comparison[:h, w + 20:] = annotated
    
    # 添加标签
    cv2.putText(comparison, "Original", (10, h - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "Detected", (w + 30, h - 10), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, comparison)
    print(f"对比图已保存: {save_path}")


def batch_detect(image_dir, weights_path="runs/detect/sar_full_temporal_innovation_train4/weights/best.pt", 
                 conf_thres=0.10, max_images=20):
    """
    批量检测目录下所有图片
    
    Args:
        image_dir: 图片目录
        weights_path: 模型权重路径
        conf_thres: 置信度阈值
        max_images: 最大检测图片数量
    """
    if not os.path.exists(image_dir):
        print(f"❌ 错误: 目录不存在: {image_dir}")
        return
    
    # 获取所有图片
    images = [f for f in os.listdir(image_dir) 
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    images = sorted(images)[:max_images]
    
    if not images:
        print(f"❌ 错误: 目录中没有图片: {image_dir}")
        return
    
    print("=" * 60)
    print(f"Batch Detection: {len(images)} images")
    print("=" * 60)
    
    # 加载模型
    model = YOLO(weights_path)
    
    total_ships = 0
    results_summary = []
    
    for i, img_name in enumerate(images):
        img_path = os.path.join(image_dir, img_name)
        
        # 执行推理
        results = model(img_path, conf=conf_thres, verbose=False)
        count = len(results[0].boxes) if results[0].boxes is not None else 0
        total_ships += count
        
        results_summary.append({
            'image': img_name,
            'ships': count
        })
        
        print(f"  [{i+1:2d}/{len(images)}] {img_name}: {count} ships")
        
        # 保存检测结果
        save_path = os.path.join("output", "detection_results", f"det_{img_name}")
        draw_detections(img_path, results, save_path)
    
    print("=" * 60)
    print(f"Summary:")
    print(f"  Total images: {len(images)}")
    print(f"  Total ships detected: {total_ships}")
    print(f"  Average ships per image: {total_ships/len(images):.2f}")
    print(f"  Results saved to: output/detection_results/")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="SAR Ship Detection")
    parser.add_argument("--weights", type=str, 
                       default="runs/detect/sar_full_temporal_innovation_train4/weights/best.pt",
                       help="Path to model weights")
    parser.add_argument("--image", type=str, 
                       default="import_data/images/train/66.png",
                       help="Path to image for detection")
    parser.add_argument("--dir", type=str, 
                       help="Directory containing images for batch detection")
    parser.add_argument("--conf", type=float, default=0.10,
                       help="Confidence threshold (default: 0.10)")
    parser.add_argument("--batch", action="store_true",
                       help="Enable batch detection mode")
    parser.add_argument("--max", type=int, default=20,
                       help="Max images for batch detection (default: 20)")
    
    args = parser.parse_args()
    
    if args.batch and args.dir:
        # 批量检测
        batch_detect(args.dir, args.weights, args.conf, args.max)
    else:
        # 单张图片检测
        detect_ship(args.image, args.weights, args.conf)
