import os
import shutil
import random
from pathlib import Path

def split_dual_folders(labels_source, images_source, labels_train, labels_val, images_train, images_val, train_ratio=0.8, seed=None):
    """
    将两个源文件夹中的文件按相同比例分割，保持文件对应关系
    
    Args:
        labels_source (str): 标签文件源文件夹路径
        images_source (str): 图像文件源文件夹路径
        labels_train (str): 标签训练集文件夹路径
        labels_val (str): 标签验证集文件夹路径
        images_train (str): 图像训练集文件夹路径
        images_val (str): 图像验证集文件夹路径
        train_ratio (float): 训练集比例，默认为0.8
        seed (int): 随机种子，用于复现实验结果，默认为None
    """
    # 设置随机种子以确保可复现性
    if seed is not None:
        random.seed(seed)
    
    # 创建所有目标文件夹
    for folder in [labels_train, labels_val, images_train, images_val]:
        os.makedirs(folder, exist_ok=True)
    
    # 获取标签文件列表（不包含扩展名，用于匹配对应图像）
    labels_path = Path(labels_source)
    label_files = [f for f in labels_path.iterdir() if f.is_file()]
    label_names = [f.stem for f in label_files]  # 只获取文件名（不含扩展名）
    
    # 检查是否有对应的图像文件
    image_source_path = Path(images_source)
    image_files = [f for f in image_source_path.iterdir() if f.is_file()]
    image_names = [f.stem for f in image_files]
    
    # 过滤出同时有标签和图像的文件
    common_names = list(set(label_names) & set(image_names))
    
    if len(common_names) != len(label_names):
        print(f"警告: 发现 {len(label_names) - len(common_names)} 个只有标签没有图像的文件")
    
    if len(common_names) != len(image_names):
        print(f"警告: 发现 {len(image_names) - len(common_names)} 个只有图像没有标签的文件")
    
    # 创建文件对列表 (label_file, image_file, name)
    paired_files = []
    for name in common_names:
        # 查找对应的标签文件
        label_file = next((f for f in label_files if f.stem == name), None)
        # 查找对应的图像文件
        image_file = next((f for f in image_files if f.stem == name), None)
        
        if label_file and image_file:
            paired_files.append((label_file, image_file, name))
    
    # 多重随机打乱以增强随机性
    for _ in range(3):  # 进行3次洗牌
        random.shuffle(paired_files)
    
    # 计算分割点
    split_point = int(len(paired_files) * train_ratio)
    
    # 分割文件
    train_pairs = paired_files[:split_point]
    val_pairs = paired_files[split_point:]
    
    # 处理训练集文件
    for label_file, image_file, name in train_pairs:
        # 复制标签文件
        shutil.copy2(label_file, Path(labels_train) / label_file.name)
        # 复制图像文件
        shutil.copy2(image_file, Path(images_train) / image_file.name)
    
    # 处理验证集文件
    for label_file, image_file, name in val_pairs:
        # 复制标签文件
        shutil.copy2(label_file, Path(labels_val) / label_file.name)
        # 复制图像文件
        shutil.copy2(image_file, Path(images_val) / image_file.name)
    
    print(f"总共处理了 {len(paired_files)} 对文件")
    print(f"训练集: {len(train_pairs)} 对文件")
    print(f"验证集: {len(val_pairs)} 对文件")

def split_single_folder(source_folder, train_folder, val_folder, train_ratio=0.8, seed=None):
    """
    单文件夹分割功能
    
    Args:
        source_folder (str): 源文件夹路径
        train_folder (str): 训练集文件夹路径
        val_folder (str): 验证集文件夹路径
        train_ratio (float): 训练集比例，默认为0.8
        seed (int): 随机种子，用于复现实验结果，默认为None
    """
    # 设置随机种子以确保可复现性
    if seed is not None:
        random.seed(seed)
    
    # 创建目标文件夹
    os.makedirs(train_folder, exist_ok=True)
    os.makedirs(val_folder, exist_ok=True)
    
    # 获取源文件夹中的所有文件
    source_path = Path(source_folder)
    files = [f for f in source_path.iterdir() if f.is_file()]
    
    # 多重随机打乱以增强随机性
    for _ in range(3):  # 进行3次洗牌
        random.shuffle(files)
    
    # 计算分割点
    split_point = int(len(files) * train_ratio)
    
    # 分割文件
    train_files = files[:split_point]
    val_files = files[split_point:]
    
    # 复制训练集文件
    for file in train_files:
        shutil.copy2(file, Path(train_folder) / file.name)
    
    # 复制验证集文件
    for file in val_files:
        shutil.copy2(file, Path(val_folder) / file.name)
    
    print(f"总共处理了 {len(files)} 个文件")
    print(f"训练集: {len(train_files)} 个文件")
    print(f"验证集: {len(val_files)} 个文件")

if __name__ == "__main__":
    # 方式1: 使用双文件夹分割（推荐用于YOLO数据集）
    split_dual_folders(
        labels_source=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\labels",
        images_source=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\images",  # 需要修改为实际图像路径
        labels_train=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\labels\train",
        labels_val=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\labels\val",
        images_train=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\images\train",  # 需要修改为实际图像训练集路径
        images_val=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\images\val",      # 需要修改为实际图像验证集路径
        train_ratio=0.8,  # 分割比例
        seed=666, # 设置随机种子以获得可复现的结果
    )
    
    # 方式2: 如果只需要处理单个文件夹，可以使用此方法
    # split_single_folder(
    #     source_folder=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg\labels",
    #     train_folder=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg\labels\train",
    #     val_folder=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg\labels\val",
    #     train_ratio=0.8,
    #     seed=42  # 设置随机种子以获得可复现的结果
    # )