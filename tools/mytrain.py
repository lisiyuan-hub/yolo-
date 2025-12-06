# mytrain.py
from ultralytics import YOLO
from pathlib import Path

if __name__ == "__main__":
    model = YOLO(r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\ultralytics\cfg\models\v8\yolov8.yaml")  # load a new model from YAML file
    model.train(
        data=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\ultralytics\cfg\datasets\robat.yaml",  # 数据集配置文件
        epochs=2000,
        batch=16,  # 训练批次，是图片一次打包给yolo的数量
        imgsz=640,  # 训练图片大小，这个值越小训练越快
        workers=1,
        amp=False,
        device=0,  # 指定使用第一个GPU进行训练
        project=str(Path(r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\runs\train")),  # 保存到 runs/train 下
        name="exp",  # 使用 exp 名称，若已存在会自动生成 exp1, exp2...
        exist_ok=False  # False 时不会覆盖已有 exp，会生成带编号的新文件夹
    )