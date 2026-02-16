from ultralytics import YOLO
import cv2

# 1. 加载你训练好的模型 (注意路径要对)
model = YOLO(r'D:\code_repo\slider_detect\runs\detect\gap_yolo11x\weights\best.pt')

# 2. 找一张没见过的图来测试
# (这里随便填一张你的图片路径)
image_path = r'D:\code_repo\yBtCrawler\src\captcha\captcha_dataset\bg\captcha_0001.png'

# 3. 开始预测
# conf=0.5 表示置信度大于 0.5 才算找到
# save=True 会把画了框的图保存下来供你查看
results = model.predict(image_path, save=True, conf=0.5)

# 4. 提取缺口坐标 (这是爬虫最需要的数据)
for r in results:
    boxes = r.boxes
    for box in boxes:
        # xyxy 格式: [左上角x, 左上角y, 右下角x, 右下角y]
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # 计算缺口中心点 x 坐标 (通常滑块只需要知道水平位置)
        center_x = (x1 + x2) / 2

        print(f"🎯 发现缺口！")
        print(f"   - 坐标范围: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
        print(f"   - 缺口中心 X: {center_x:.1f}")
        print(f"   - 置信度: {box.conf.item():.4f}")

# 预测结果图片会保存在 runs/detect/predict/ 文件夹里，你可以去看看准不准