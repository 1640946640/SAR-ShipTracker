from ultralytics import YOLO
import os
# 修复 Windows 下 OpenMP 库冲突导致的崩溃
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def train():
    print("正在加载 SAR 创新模型 (SAAC + CSAF + Detect_ReID)...")
    # 1. 初始化我们创新的 SAR 专用模型
    model = YOLO("yolo11-sar.yaml")
    print("模型加载成功！")

    # 2. 开始训练
    print("开始在 GPU 上进行训练...")
    try:
        results = model.train(
            data="data.yaml",
            epochs=100,
            imgsz=640,       # 恢复为标准尺寸
            batch=16,        # GPU 训练可以使用更大的 batch
            workers=4,       # 启用多线程数据加载
            amp=True,        # 启用自动混合精度加速
            val=True,        # 启用验证
            plots=True,      # 启用绘图
            save=True,       # 启用保存
            name="sar_innovation_gpu_train",
            project="runs/detect",
            device=0         # 指定使用 GPU (device 0)
        )
        print("训练完成！")
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    train()
