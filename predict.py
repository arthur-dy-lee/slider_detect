from ultralytics import YOLO
import cv2

# 加载你刚才训练好的 best.pt (注意路径可能需要根据实际情况微调)
model = YOLO('runs/detect/gap_yolo11x/weights/best.pt')

# 随便找一张没见过的图测试
image_path = "D:/code_repo/yBtCrawler/src/captcha/captcha_dataset/bg/captcha_0047.png"

# 预测
results = model.predict(image_path, save=True, conf=0.5)

# 打印坐标
for r in results:
    for box in r.boxes:
        print(f"找到缺口，坐标: {box.xyxy.tolist()}")
        print(f"置信度: {box.conf.item()}")

# 结果图片会保存在 runs/detect/predict/ 文件夹里
