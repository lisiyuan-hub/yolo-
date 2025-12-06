from PIL import Image
import os

def convert_to_1inch_photo(input_path, output_path):
    """
    将证件照片转换为一寸免冠照
    
    参数:
    input_path: 输入文件路径
    output_path: 输出文件路径
    """
    
    # 一寸照片标准尺寸（像素）- 基于300dpi打印分辨率
    # 宽度: 2.5cm = 2.5 * 300 / 2.54 ≈ 295像素
    # 高度: 3.5cm = 3.5 * 300 / 2.54 ≈ 413像素
    target_size = (295, 413)
    
    try:
        # 打开原始图像
        with Image.open(input_path) as img:
            # 转换为RGB模式（确保输出为JPG格式）
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 获取原始尺寸
            original_width, original_height = img.size
            
            # 计算裁剪区域，保持中心位置
            # 假设人脸在照片中央，保留合适比例进行裁剪
            if original_width / original_height > target_size[0] / target_size[1]:
                # 宽度相对过大，以高度为准裁剪宽度
                new_height = original_height
                new_width = int(original_height * target_size[0] / target_size[1])
                left = (original_width - new_width) // 2
                top = 0
            else:
                # 高度相对过大，以宽度为准裁剪高度
                new_width = original_width
                new_height = int(original_width * target_size[1] / target_size[0])
                left = 0
                top = (original_height - new_height) // 2
            
            right = left + new_width
            bottom = top + new_height
            
            # 裁剪图像
            img_cropped = img.crop((left, top, right, bottom))
            
            # 调整到目标尺寸
            img_resized = img_cropped.resize(target_size, Image.Resampling.LANCZOS)
            
            # 保存图像并控制文件大小
            quality = 95  # 初始质量
            img_resized.save(output_path, 'JPEG', quality=quality, optimize=True)
            
            # 如果文件大小超过150KB，则降低质量重新保存
            while os.path.getsize(output_path) > 150 * 1024 and quality > 10:
                quality -= 5
                img_resized.save(output_path, 'JPEG', quality=quality, optimize=True)
            
            print(f"转换完成！文件已保存至: {output_path}")
            print(f"文件大小: {os.path.getsize(output_path) / 1024:.2f} KB")
            print(f"图像尺寸: {img_resized.size}")
            
    except Exception as e:
        print(f"处理过程中出现错误: {e}")

def batch_convert_photos(input_dir, output_dir):
    """
    批量转换目录中的所有图片文件
    
    参数:
    input_dir: 输入目录路径
    output_dir: 输出目录路径
    """
    # 支持的图片格式
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    
    # 创建输出目录（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 遍历输入目录中的所有文件
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(supported_formats):
            input_path = os.path.join(input_dir, filename)
            # 输出文件名为原文件名加上_1inch后缀
            name, ext = os.path.splitext(filename)
            output_filename = f"{name}_1inch.jpg"
            output_path = os.path.join(output_dir, output_filename)
            
            print(f"正在处理: {filename}")
            convert_to_1inch_photo(input_path, output_path)

# 使用示例
if __name__ == "__main__":
    # 指定输入和输出文件夹路径
    input_directory = r"F:\保研\个人材料\证件照"  # 输入文件夹路径
    output_directory = r"F:\保研\个人材料\证件照\一寸照"  # 输出文件夹路径
    
    # 检查输入目录是否存在
    if not os.path.exists(input_directory):
        print(f"错误：找不到输入目录 {input_directory}")
    else:
        batch_convert_photos(input_directory, output_directory)