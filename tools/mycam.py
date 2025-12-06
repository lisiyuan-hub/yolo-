# ...existing code...
import cv2
from pathlib import Path
from ultralytics import YOLO

# 指向你训练得到的权重文件（请确认文件名是 best.pt 或你实际的文件名）
weights = Path(r"runs\detect\train2\weights\best.pt")
if not weights.exists():
    raise FileNotFoundError(f"权重文件不存在: {weights}")

model = YOLO(str(weights))
# 如需使用 GPU，可启用下一行（确保有可用的 CUDA）
# model.to("cuda")

results = model(
    source=0,       # 摄像头设备索引，0 为默认摄像头
    stream=True,    # 实时流
    conf=0.25,      # 置信度阈值，根据需要调整
    # device=0      # 某些版本支持在调用时传 device 参数
)

for result in results:
    plotted = result.plot()
    cv2.imshow("YOLO Inference", plotted)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
# ...existing code...