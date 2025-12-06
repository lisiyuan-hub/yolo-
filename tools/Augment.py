import torch
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import os
import random
import uuid
random.seed(0)
 
 
class DataAugmentationOnDetection:
    def __init__(self):
        super(DataAugmentationOnDetection, self).__init__()
 
    # 以下的几个参数类型中，image的类型全部如下类型
    # 参数类型： image：Image.open(path)
    def resize_keep_ratio(self, image, boxes, target_size):
        """
            参数类型： image：Image.open(path)， boxes:Tensor， target_size:int
            功能：将图像缩放到size尺寸，调整相应的boxes,同时保持长宽比（最长的边是target size
        """
        old_size = image.size[0:2]  # 原始图像大小
        # 取最小的缩放比例
        ratio = min(float(target_size) / (old_size[i]) for i in range(len(old_size)))  # 计算原始图像宽高与目标图像大小的比例，并取其中的较小值
        new_size = tuple([int(i * ratio) for i in old_size])  # 根据上边求得的比例计算在保持比例前提下得到的图像大小
        # boxes 不用变化，因为是等比例变化
        return image.resize(new_size, Image.BILINEAR), boxes
 
    def resizeDown_keep_ratio(self, image, boxes, target_size):
        """ 与上面的函数功能类似，但它只降低图片的尺寸，不会扩大图片尺寸"""
        old_size = image.size[0:2]  # 原始图像大小
        # 取最小的缩放比例
        ratio = min(float(target_size) / (old_size[i]) for i in range(len(old_size)))  # 计算原始图像宽高与目标图像大小的比例，并取其中的较小值
        ratio = min(ratio, 1)
        new_size = tuple([int(i * ratio) for i in old_size])  # 根据上边求得的比例计算在保持比例前提下得到的图像大小
 
        # boxes 不用变化，因为是等比例变化
        return image.resize(new_size, Image.BILINEAR), boxes
 
    def resize(self, img, boxes, size):
        # ---------------------------------------------------------
        # 类型为 img=Image.open(path)，boxes:Tensor，size:int
        # 功能为：将图像长和宽缩放到指定值size，并且相应调整boxes
        # ---------------------------------------------------------
        return img.resize((size, size), Image.BILINEAR), boxes
 
    def random_flip_horizon(self, img, boxes, h_rate=1):
        # -------------------------------------
        # 随机水平翻转
        # -------------------------------------
        if np.random.random() < h_rate:
            transform = transforms.RandomHorizontalFlip(p=1)
            img = transform(img)
            if len(boxes) > 0 and boxes.numel() > 0:
                x = 1 - boxes[:, 1]
                boxes[:, 1] = x
        return img, boxes
 
    def random_flip_vertical(self, img, boxes, v_rate=1):
        # 随机垂直翻转
        if np.random.random() < v_rate:
            transform = transforms.RandomVerticalFlip(p=1)
            img = transform(img)
            if len(boxes) > 0 and boxes.numel() > 0:
                y = 1 - boxes[:, 2]
                boxes[:, 2] = y
        return img, boxes
 
    def center_crop(self, img, boxes, target_size=None):
        # -------------------------------------
        # 中心裁剪 ，裁剪成 (size, size) 的正方形, 仅限图形，w,h
        # 这里用比例是很难算的，转成x1,y1, x2, y2格式来计算
        # -------------------------------------
        w, h = img.size
        size = min(w, h)
        if len(boxes) > 0 and boxes.numel() > 0:
            # 转换到xyxy格式
            label = boxes[:, 0].reshape([-1, 1])
            x_, y_, w_, h_ = boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]
            x1 = (w * x_ - 0.5 * w * w_).reshape([-1, 1])
            y1 = (h * y_ - 0.5 * h * h_).reshape([-1, 1])
            x2 = (w * x_ + 0.5 * w * w_).reshape([-1, 1])
            y2 = (h * y_ + 0.5 * h * h_).reshape([-1, 1])
            boxes_xyxy = torch.cat([x1, y1, x2, y2], dim=1)
            # 边框转换
            if w > h:
                boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]] - (w - h) / 2
            else:
                boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]] - (h - w) / 2
            in_boundary = [i for i in range(boxes_xyxy.shape[0])]
            for i in range(boxes_xyxy.shape[0]):
                # 判断x是否超出界限
                if (boxes_xyxy[i, 0] < 0 and boxes_xyxy[i, 2] < 0) or (boxes_xyxy[i, 0] > size and boxes_xyxy[i, 2] > size):
                    if i in in_boundary:
                        in_boundary.remove(i)
                # 判断y是否超出界限
                elif (boxes_xyxy[i, 1] < 0 and boxes_xyxy[i, 3] < 0) or (boxes_xyxy[i, 1] > size and boxes_xyxy[i, 3] > size):
                    if i in in_boundary:
                        in_boundary.remove(i)
            if len(in_boundary) > 0:
                boxes_xyxy = boxes_xyxy[in_boundary]
                boxes = boxes_xyxy.clamp(min=0, max=size).reshape([-1, 4])  # 压缩到固定范围
                label = label[in_boundary]
                # 转换到YOLO格式
                x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
                xc = ((x1 + x2) / (2 * size)).reshape([-1, 1])
                yc = ((y1 + y2) / (2 * size)).reshape([-1, 1])
                wc = ((x2 - x1) / size).reshape([-1, 1])
                hc = ((y2 - y1) / size).reshape([-1, 1])
                boxes = torch.cat([label.reshape([-1, 1]), xc, yc, wc, hc], dim=1)
                # 图像转换
                transform = transforms.CenterCrop(size)
                img = transform(img)
                if target_size:
                    img = img.resize((target_size, target_size), Image.BILINEAR)
                return img, boxes
            else:
                # 图像转换
                transform = transforms.CenterCrop(size)
                img = transform(img)
                if target_size:
                    img = img.resize((target_size, target_size), Image.BILINEAR)
                return img, torch.empty(0, 5)
        # 图像转换
        transform = transforms.CenterCrop(size)
        img = transform(img)
        if target_size:
            img = img.resize((target_size, target_size), Image.BILINEAR)
        return img, torch.empty(0, 5)
 
    # ------------------------------------------------------
    # 以下img皆为Tensor类型
    # ------------------------------------------------------
 
    def random_bright(self, img, u=120, p=1):
        # -------------------------------------
        # 随机亮度变换
        # -------------------------------------
        if np.random.random() < p:
            alpha=np.random.uniform(-u, u)/255
            img += alpha
            img=img.clamp(min=0.0, max=1.0)
        return img
 
    def random_contrast(self, img, lower=0.5, upper=1.5, p=1):
        # -------------------------------------
        # 随机增强对比度
        # -------------------------------------
        if np.random.random() < p:
            alpha=np.random.uniform(lower, upper)
            img*=alpha
            img=img.clamp(min=0, max=1.0)
        return img
 
    def random_saturation(self, img,lower=0.5, upper=1.5, p=1):
        # 随机饱和度变换，针对彩色三通道图像，中间通道乘以一个值
        if np.random.random() < p:
            alpha=np.random.uniform(lower, upper)
            img[1]=img[1]*alpha
            img[1]=img[1].clamp(min=0,max=1.0)
        return img
 
    def add_gasuss_noise(self, img, mean=0, std=0.1):
        noise=torch.normal(mean,std,img.shape)
        img+=noise
        img=img.clamp(min=0, max=1.0)
        return img
 
    def add_salt_noise(self, img):
        noise=torch.rand(img.shape)
        alpha=np.random.random()/5 + 0.7
        img[noise[:,:,:]>alpha]=1.0
        return img
 
    def add_pepper_noise(self, img):
        noise=torch.rand(img.shape)
        alpha=np.random.random()/5 + 0.7
        img[noise[:, :, :]>alpha]=0
        return img
 
 
def plot_pics(img, boxes):
    # 显示图像和候选框，img是Image.Open()类型, boxes是Tensor类型
    plt.imshow(img)
    label_colors = [(213, 110, 89)]
    w, h = img.size
    for i in range(boxes.shape[0]):
        box = boxes[i, 1:]
        xc, yc, wc, hc = box
        x = w * xc - 0.5 * w * wc
        y = h * yc - 0.5 * h * hc
        box_w, box_h = w * wc, h * hc
        plt.gca().add_patch(plt.Rectangle(xy=(x, y), width=box_w, height=box_h,
                                          edgecolor=[c / 255 for c in label_colors[0]],
                                          fill=False, linewidth=2))
    plt.show()
 
def get_image_list(image_path):
    # 根据图片文件，查找所有图片并返回列表
    files_list = []
    for root, sub_dirs, files in os.walk(image_path):
        for special_file in files:
            if special_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
                files_list.append(special_file)
    return files_list
 
def get_label_file(label_path, image_name):
    # 根据图片信息，查找对应的label
    fname = os.path.join(label_path, image_name[0: image_name.rfind('.')]+".txt")
    data2 = []
    if not os.path.exists(fname):
        print(f"警告: 标签文件不存在 {fname}")
        return data2
    if os.path.getsize(fname) == 0:
        print(f"警告: 标签文件为空 {fname}")
        return data2
    else:
        with open(fname, 'r', encoding='utf-8') as infile:
            # 读取并转换标签
            for line_num, line in enumerate(infile, 1):
                data_line = line.strip("\n").split()
                if len(data_line) == 0:
                    continue  # 跳过空行
                if len(data_line) != 5:
                    print(f"警告: 标签文件 {fname} 第 {line_num} 行格式错误，期望5列但得到 {len(data_line)} 列")
                    continue
                try:
                    data2.append([float(i) for i in data_line])
                except ValueError as e:
                    print(f"警告: 标签文件 {fname} 第 {line_num} 行数据转换错误: {e}")
                    continue
    return data2
 
 
def save_Yolo(img, boxes, image_save_path, label_save_path, prefix, image_name):
    # img: 需要时Image类型的数据， prefix 前缀
    # 将结果保存到指定的路径中，保持images和labels文件夹的一一对应
    try:
        # 生成唯一的文件名前缀
        unique_id = str(uuid.uuid4())[:8]
        base_name = image_name[0:image_name.rfind('.')]
        extension = image_name[image_name.rfind('.'):]
        new_image_name = f"{base_name}_{prefix}_{unique_id}{extension}"
        new_label_name = f"{base_name}_{prefix}_{unique_id}.txt"
        
        # 保存图像到images文件夹
        img.save(os.path.join(image_save_path, new_image_name))
        
        # 保存标签到labels文件夹
        with open(os.path.join(label_save_path, new_label_name), 'w', encoding="utf-8") as f:
            if len(boxes) > 0 and boxes.numel() > 0:  # 判断是否为空
                # 写入新的label到文件中
                for data in boxes:
                    str_in = ""
                    for i, a in enumerate(data):
                        if i == 0:
                            str_in += str(int(a))
                        else:
                            str_in += " " + str(float(a))
                    f.write(str_in + '\n')
        
        print(f"保存增强图像: {new_image_name}")
        print(f"保存增强标签: {new_label_name}")
        return new_image_name, new_label_name
    except Exception as e:
        print(f"ERROR: 保存文件 {image_name} 时出错: {e}")
        return None, None
 
 
def runAugumentation(image_path, label_path):
    # 直接在原始文件夹中保存增强数据
    image_list = get_image_list(image_path)
    print(f"找到 {len(image_list)} 个图像文件")
    
    # 确保labels文件夹存在
    if not os.path.exists(label_path):
        os.makedirs(label_path)
        print(f"创建标签文件夹: {label_path}")
    
    augmentation_count = 0
    
    for idx, image_name in enumerate(image_list):
        print(f"[{idx+1}/{len(image_list)}] 处理: {image_name}")
        try:
            img = Image.open(os.path.join(image_path, image_name))
            boxes = get_label_file(label_path, image_name)
            
            # 检查boxes数据是否有效
            if len(boxes) == 0:
                print(f"警告: {image_name} 没有有效的标签数据")
                boxes = torch.empty(0, 5)  # 创建空的5列tensor
            else:
                # 检查是否有不完整的行
                valid_boxes = []
                for i, box in enumerate(boxes):
                    if len(box) == 5:
                        valid_boxes.append(box)
                    else:
                        print(f"警告: {image_name} 的第 {i+1} 个边界框有 {len(box)} 个值，期望是5个")
                
                if len(valid_boxes) == 0:
                    boxes = torch.empty(0, 5)
                else:
                    boxes = torch.tensor(valid_boxes)
            
            # 创建数据增强对象
            DAD = DataAugmentationOnDetection()
 
            """ 执行数据增强 """
            # 水平翻转
            t_img, t_boxes = DAD.random_flip_horizon(img, boxes.clone() if boxes.numel() > 0 else boxes)
            save_Yolo(t_img, t_boxes, image_path, label_path, "flip_h", image_name)
            augmentation_count += 1
            
            # 垂直翻转
            t_img, t_boxes = DAD.random_flip_vertical(img, boxes.clone() if boxes.numel() > 0 else boxes)
            save_Yolo(t_img, t_boxes, image_path, label_path, "flip_v", image_name)
            augmentation_count += 1
            
            # 中心裁剪
            t_img, t_boxes = DAD.center_crop(img, boxes.clone() if boxes.numel() > 0 else boxes, 1024)
            save_Yolo(t_img, t_boxes, image_path, label_path, "crop", image_name)
            augmentation_count += 1
 
            """ 图像变换，用tensor类型"""
            to_tensor = transforms.ToTensor()
            to_image = transforms.ToPILImage()
            img_tensor = to_tensor(img)
 
            # 随机亮度
            t_img = DAD.random_bright(img_tensor.clone())
            save_Yolo(to_image(t_img), boxes, image_path, label_path, "bright", image_name)
            augmentation_count += 1
            
            # 随机对比度
            t_img = DAD.random_contrast(img_tensor.clone())
            save_Yolo(to_image(t_img), boxes, image_path, label_path, "contrast", image_name)
            augmentation_count += 1
            
            # 随机饱和度
            t_img = DAD.random_saturation(img_tensor.clone())
            save_Yolo(to_image(t_img), boxes, image_path, label_path, "saturation", image_name)
            augmentation_count += 1
            
            # 高斯噪声
            t_img = DAD.add_gasuss_noise(img_tensor.clone())
            save_Yolo(to_image(t_img), boxes, image_path, label_path, "gaussian", image_name)
            augmentation_count += 1
            
            # 盐噪声
            t_img = DAD.add_salt_noise(img_tensor.clone())
            save_Yolo(to_image(t_img), boxes, image_path, label_path, "salt", image_name)
            augmentation_count += 1
            
            # 胡椒噪声
            t_img = DAD.add_pepper_noise(img_tensor.clone())
            save_Yolo(to_image(t_img), boxes, image_path, label_path, "pepper", image_name)
            augmentation_count += 1
 
            print(f"[{idx+1}/{len(image_list)}] 完成: {image_name} (生成8个增强样本)")
            
        except Exception as e:
            print(f"错误处理图像 {image_name}: {e}")
            continue
    
    print(f"数据增强完成! 总共生成 {augmentation_count} 个增强样本")
 
 
if __name__ == '__main__':
    # 图像和标签文件夹（直接在原始文件夹中保存增强数据）
    image_path = r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg\images"
    label_path = r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg\images_json"
    
    # 检查输入路径
    if not os.path.exists(image_path):
        print(f"错误: 图像路径不存在: {image_path}")
        exit(1)
    
    # 运行数据增强
    runAugumentation(image_path, label_path)