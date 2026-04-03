import os
import sys
from ultralytics import YOLO

# 修复 Windows 下 OpenMP 库冲突导致的崩溃
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def prepare_temporal_manifest():
    train_dir = os.path.join("import_data", "images", "train")
    manifest_path = os.path.join("import_data", "temporal_train.txt")
    
    # 用户提供的连续帧对 (t-1, t)
    temporal_pairs = [
        (3, 47), (4, 48), (6, 49), (7, 50), (13, 52), (14, 53), (15, 54), 
        (16, 55), (17, 56), (18, 57), (19, 58), (20, 59), (26, 61), 
        (27, 62), (28, 63), (29, 64), (30, 65), (31, 66), (42, 72)
    ]
    
    # 获取目录下所有图片
    all_images = sorted([f for f in os.listdir(train_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    
    # 建立映射：尝试提取数字 ID，如果提取不到则使用完整文件名作为键
    image_map = {}
    for f in all_images:
        name_stem = os.path.splitext(f)[0]
        try:
            img_id = int(name_stem)
            image_map[img_id] = f
        except ValueError:
            image_map[f] = f
    
    ordered_images = []
    used_filenames = set()
    
    # 1. 首先放入指定的连续帧对
    for prev_id, curr_id in temporal_pairs:
        if prev_id in image_map and curr_id in image_map:
            prev_file = image_map[prev_id]
            curr_file = image_map[curr_id]
            if prev_file not in used_filenames and curr_file not in used_filenames:
                ordered_images.append(os.path.join(train_dir, prev_file))
                ordered_images.append(os.path.join(train_dir, curr_file))
                used_filenames.add(prev_file)
                used_filenames.add(curr_file)
    
    # 2. 放入剩余的所有图片
    for f in all_images:
        if f not in used_filenames:
            ordered_images.append(os.path.join(train_dir, f))
            used_filenames.add(f)
            
    # 写入 manifest 文件
    with open(manifest_path, 'w', encoding='utf-8') as f:
        for img_path in ordered_images:
            f.write(img_path + '\n')
            
    print(f"Generated temporal manifest: {manifest_path}, images: {len(ordered_images)}", flush=True)
    return manifest_path

def train_temporal():
    # 1. Prepare data manifest
    manifest_path = prepare_temporal_manifest()
    
    # 2. Load model - 优先使用迁移学习（预训练权重）
    # 查找预训练模型，支持多个可能的位置
    pretrained_options = [
        os.path.join("runs", "detect", "sar_innovation_gpu_train3", "weights", "best.pt"),
        os.path.join("runs", "detect", "sar_full_temporal_innovation_train4", "weights", "best.pt"),
        os.path.join("runs", "detect", "sar_full_temporal_innovation_train", "weights", "best.pt"),
    ]
    
    pretrained_path = None
    for opt in pretrained_options:
        if os.path.exists(opt):
            pretrained_path = opt
            break
    
    if pretrained_path:
        print(f"✅ 使用迁移学习: {pretrained_path}", flush=True)
        model = YOLO(pretrained_path)
    else:
        print("⚠️ 未找到预训练权重，将从 yolo11-sar.yaml 从零开始训练", flush=True)
        print("⚠️ 注意：从零训练可能导致第一帧检测失败！", flush=True)
        model = YOLO("yolo11-sar.yaml")
    
    # 3. Start training
    print("Starting Multi-temporal Training...", flush=True)
    model.train(
        data="data.yaml", 
        epochs=100,          # 减少到100轮，根据早停可能更少
        imgsz=640,
        batch=16,
        workers=0,
        device=0,
        name="sar_full_temporal_innovation_train",
        # ========== 早停和正则化参数 ==========
        patience=50,         # 20轮验证损失无改善则停止
        lr0=0.01,            # 初始学习率
        lrf=0.01,            # 最终学习率（余弦退火）
        mosaic=1.0,          # Mosaic增强（保持）
        mixup=0.1,           # MixUp增强（降低强度减少过拟合）
        copy_paste=0.1,      # Copy-Paste增强（降低）
        # 权重衰减
        weight_decay=0.0005,
        # 关闭冗余日志
        verbose=False,
        # 保存间隔
        save_period=10,
    )
    
    print("\n训练完成！")
    print("最佳权重保存在: runs/detect/sar_full_temporal_innovation_train/weights/best.pt")
    print("\n 使用新权重进行检测:")
    print("python sar_reid_tracker.py --weights runs/detect/sar_full_temporal_innovation_train/weights/best.pt")

if __name__ == '__main__':
    train_temporal()
