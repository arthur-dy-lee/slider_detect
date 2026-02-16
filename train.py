from ultralytics import YOLO
import torch

def main():
    # 0. 检查显卡是否就绪 (仪式感)
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("警告：正在使用 CPU 训练！")

    # 1. 加载模型
    # yolo11x.pt 是目前最强版本，会自动下载
    model = YOLO('yolo11x.pt')

    # 2. 开始训练
    model.train(
        data='data.yaml',   # 指定刚才创建的配置文件
        epochs=100,         # 训练100轮 (缺口识别通常 50 轮就收敛了)
        imgsz=640,          # 图片大小
        batch=16,           # 5090 显存巨大，设 32 或 64 都可以，加速训练
        device=0,           # 强制使用第一张显卡
        workers=2,          # 数据加载线程数
        name='gap_yolo11x', # 训练结果保存的文件夹名称
        exist_ok=True,      # 如果文件夹存在则覆盖
        amp=True            # 开启混合精度训练 (5090 必须开，速度飞快)
    )

    # 3. 简单验证一下
    # 模型训练完会自动保存 best.pt，这里加载并测试一张图
    print("训练完成，开始验证...")
    metrics = model.val()
    print(f"验证集 mAP50: {metrics.box.map50}")

if __name__ == '__main__':
    # Windows下多进程必须放在 main 块中
    main()
