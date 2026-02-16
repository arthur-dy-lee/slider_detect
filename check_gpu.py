import torch
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"Current Device: {torch.cuda.get_device_name(0)}")

# 这一步非常关键，看看它是否支持你的架构
if torch.cuda.is_available():
    try:
        # 尝试进行一次简单的计算
        x = torch.randn(1, device='cuda')
        print("CUDA Test: Success! (计算成功)")
    except Exception as e:
        print(f"CUDA Test: Failed! ({e})")