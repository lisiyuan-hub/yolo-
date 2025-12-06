import os
import shutil

def separate_files(source_folder, image_dest_folder, json_dest_folder):
    """
    将源文件夹中的图片文件和JSON文件分别复制到不同的目标文件夹
    
    Args:
        source_folder (str): 源文件夹路径
        image_dest_folder (str): 图片文件目标文件夹路径
        json_dest_folder (str): JSON文件目标文件夹路径
    """
    
    # 创建目标文件夹（如果不存在）
    os.makedirs(image_dest_folder, exist_ok=True)
    os.makedirs(json_dest_folder, exist_ok=True)
    
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    # 遍历源文件夹中的所有文件
    for filename in os.listdir(source_folder):
        file_path = os.path.join(source_folder, filename)
        
        # 只处理文件，跳过文件夹
        if os.path.isfile(file_path):
            # 获取文件扩展名
            _, extension = os.path.splitext(filename.lower())
            
            # 根据文件扩展名分类处理
            if extension in image_extensions:
                # 复制图片文件到图片目标文件夹
                dest_path = os.path.join(image_dest_folder, filename)
                shutil.copy2(file_path, dest_path)
                print(f"已复制图片文件: {filename}")
            elif extension == '.json':
                # 复制JSON文件到JSON目标文件夹
                dest_path = os.path.join(json_dest_folder, filename)
                shutil.copy2(file_path, dest_path)
                print(f"已复制JSON文件: {filename}")

# 使用示例
if __name__ == "__main__":
    # 设置路径
    source_folder = r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\DTAT"
    image_dest_folder = r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\images"
    json_dest_folder = r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\json"
    
    # 执行分离操作
    separate_files(source_folder, image_dest_folder, json_dest_folder)
    print("文件分离完成！")