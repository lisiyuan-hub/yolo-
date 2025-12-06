import os
from PIL import Image

# 定义图片所在的文件夹路径
folder_path = r'E:\Deepleraning\ultralytics-8.3.163\datasets\robat_seg'
# 获取文件夹中所有文件的名称
file_names = os.listdir(folder_path)
# 遍历所有文件
for file_name in file_names:
    # 检查文件是否为图片格式
    if file_name.lower().endswith(('.bmp', '.jpg', '.jpeg', '.png')):
        # 构造完整的文件路径
        file_path = os.path.join(folder_path, file_name)
        # 打开图片文件
        image = Image.open(file_path)
        # 如果图片具有RGBA模式以外的模式，转换为RGB模式（PNG支持透明度）
        if image.mode in ("RGBA", "P"):
            image = image.convert("RGBA")
        else:
            image = image.convert("RGB")
        # 构造新的文件名和格式
        new_file_name = os.path.splitext(file_name)[0] + '.png'
        new_file_path = os.path.join(folder_path, new_file_name)
        # 保存为新格式的图片，显式指定格式为PNG
        image.save(new_file_path, 'PNG')
        # 如果原文件不是PNG格式，则删除原文件
        if not file_name.lower().endswith('.png'):
            os.remove(file_path)
            print(f"已删除原文件: {file_name}，已保存为: {new_file_name}")
        else:
            print(f"文件 {file_name} 已是PNG格式，无需转换")