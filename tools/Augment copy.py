import time
import random
import cv2
import os
import numpy as np
from skimage.util import random_noise
import base64
import json
import re
from copy import deepcopy
import argparse

# 图像均为cv2读取
class DataAugmentForObjectDetection():
    def __init__(self, change_light_rate=0.5,
                 add_noise_rate=0.5, random_point=0.5, flip_rate=0.5, shift_rate=0.5, 
                 gaussian_blur_rate=0.5, exposure_rate=0.5, salt_noise_rate=0.5,
                 rand_point_percent=0.03,
                 is_addNoise=True, is_changeLight=True, is_random_point=True, 
                 is_shift_pic_bboxes=True, is_filp_pic_bboxes=True,
                 is_gaussian_blur=True, is_change_exposure=True, is_salt_noise=True):
        # 配置各个操作的属性
        self.change_light_rate = change_light_rate
        self.add_noise_rate = add_noise_rate
        self.random_point = random_point
        self.flip_rate = flip_rate
        self.shift_rate = shift_rate
        self.gaussian_blur_rate = gaussian_blur_rate
        self.exposure_rate = exposure_rate
        self.salt_noise_rate = salt_noise_rate

        self.rand_point_percent = rand_point_percent

        # 是否使用某种增强方式
        self.is_addNoise = is_addNoise
        self.is_changeLight = is_changeLight
        self.is_random_point = is_random_point
        self.is_filp_pic_bboxes = is_filp_pic_bboxes
        self.is_shift_pic_bboxes = is_shift_pic_bboxes
        self.is_gaussian_blur = is_gaussian_blur
        self.is_change_exposure = is_change_exposure
        self.is_salt_noise = is_salt_noise

    # 加噪声
    def _addNoise(self, img):
        rng = np.random.default_rng(int(time.time()))
        return random_noise(img, rng=rng) * 255

    # 调整亮度
    def _changeLight(self, img):
        alpha = random.uniform(0.8, 1)
        blank = np.zeros(img.shape, img.dtype)
        return cv2.addWeighted(img, alpha, blank, 1 - alpha, 0)

    # 高斯模糊
    def _gaussian_blur(self, img):
        return cv2.GaussianBlur(img, (5, 5), 0)

    # 改变曝光度
    def _change_exposure(self, img):
        # 随机选择减少或增加曝光
        if random.random() > 0.5:
            # 减少曝光
            reduce = 0.5
            g = 10
            h, w, ch = img.shape
            add = np.zeros([h, w, ch], img.dtype)
            return cv2.addWeighted(img, reduce, add, 1-reduce, g)
        else:
            # 增加曝光
            increase = 1.4
            g = 10
            h, w, ch = img.shape
            add = np.zeros([h, w, ch], img.dtype)
            return cv2.addWeighted(img, increase, add, 1-increase, g)

    # 椒盐噪声
    def _add_salt_noise(self, img):
        percentage = 0.005
        dst = img.copy()
        num = int(percentage * img.shape[0] * img.shape[1])
        for i in range(num):
            rand_x = random.randint(0, img.shape[0] - 1)
            rand_y = random.randint(0, img.shape[1] - 1)
            if random.randint(0, 1) == 0:
                dst[rand_x, rand_y] = 0
            else:
                dst[rand_x, rand_y] = 255
        return dst

    # 随机的改变点的值
    def _addRandPoint(self, img):
        percent = self.rand_point_percent
        num = int(percent * img.shape[0] * img.shape[1])
        for i in range(num):
            rand_x = random.randint(0, img.shape[0] - 1)
            rand_y = random.randint(0, img.shape[1] - 1)
            if random.randint(0, 1) == 0:
                img[rand_x, rand_y] = 0
            else:
                img[rand_x, rand_y] = 255
        return img

    # 平移
    def _shift_pic_bboxes(self, img, json_info):

        # ---------------------- 平移图像 ----------------------
        h, w, _ = img.shape
        x_min = w
        x_max = 0
        y_min = h
        y_max = 0

        shapes = json_info['shapes']
        for shape in shapes:
            points = np.array(shape['points'])
            x_min = min(x_min, points[:, 0].min())
            y_min = min(y_min, points[:, 1].min())
            x_max = max(x_max, points[:, 0].max())
            y_max = max(y_max, points[:, 1].max())

        d_to_left = x_min  # 包含所有目标框的最大左移动距离
        d_to_right = w - x_max  # 包含所有目标框的最大右移动距离
        d_to_top = y_min  # 包含所有目标框的最大上移动距离
        d_to_bottom = h - y_max  # 包含所有目标框的最大下移动距离

        x = random.uniform(-(d_to_left - 1) / 3, (d_to_right - 1) / 3)
        y = random.uniform(-(d_to_top - 1) / 3, (d_to_bottom - 1) / 3)

        M = np.float32([[1, 0, x], [0, 1, y]])  # x为向左或右移动的像素值,正为向右负为向左; y为向上或者向下移动的像素值,正为向下负为向上
        shift_img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

        # ---------------------- 平移boundingbox ----------------------
        for shape in shapes:
            for p in shape['points']:
                p[0] += x
                p[1] += y
        return shift_img, json_info

    # 镜像
    def _filp_pic_bboxes(self, img, json_info):

        # ---------------------- 翻转图像 ----------------------
        h, w, _ = img.shape

        sed = random.random()

        if 0 < sed < 0.33:  # 0.33的概率水平翻转，0.33的概率垂直翻转,0.33是对角反转
            flip_img = cv2.flip(img, 0)  # _flip_x
            inver = 0
        elif 0.33 < sed < 0.66:
            flip_img = cv2.flip(img, 1)  # _flip_y
            inver = 1
        else:
            flip_img = cv2.flip(img, -1)  # flip_x_y
            inver = -1

        # ---------------------- 调整boundingbox ----------------------
        shapes = json_info['shapes']
        for shape in shapes:
            for p in shape['points']:
                if inver == 0:
                    p[1] = h - p[1]
                elif inver == 1:
                    p[0] = w - p[0]
                elif inver == -1:
                    p[0] = w - p[0]
                    p[1] = h - p[1]

        return flip_img, json_info

    # 图像增强方法
    # 图像增强方法
  # 图像增强方法
    def dataAugment(self, img, dic_info):
        # 保证至少有一种数据增强生效
        img_copy = img.copy()
        dic_info_copy = deepcopy(dic_info)
        
        # 确保翻转一定会被应用
        if self.is_filp_pic_bboxes and random.random() < self.flip_rate:
            img_copy, dic_info_copy = self._filp_pic_bboxes(img_copy, dic_info_copy)
        
        # 定义所有其他可选的增强方法
        # 格式: (is_enabled, rate, func, needs_bboxes, is_light_type)
        augmentations = [
            (self.is_changeLight, self.change_light_rate, self._changeLight, False, True),      # 亮度调整
            (self.is_addNoise, self.add_noise_rate, self._addNoise, False, False),             # 噪声
            (self.is_random_point, self.random_point, self._addRandPoint, False, False),       # 随机点
            (self.is_shift_pic_bboxes, self.shift_rate, self._shift_pic_bboxes, True, False),  # 平移
            (self.is_gaussian_blur, self.gaussian_blur_rate, self._gaussian_blur, False, False), # 高斯模糊
            (self.is_change_exposure, self.exposure_rate, self._change_exposure, False, False),  # 曝光调整
            (self.is_salt_noise, self.salt_noise_rate, self._add_salt_noise, False, False)      # 椒盐噪声
        ]
        
        # 筛选出启用且满足概率条件的增强方法
        available_augmentations = []
        for is_enabled, rate, func, needs_bboxes, is_light_type in augmentations:
            if is_enabled:
                # 根据是否是亮度调整使用不同的概率判断方式
                if (is_light_type and random.random() > rate) or (not is_light_type and random.random() < rate):
                    available_augmentations.append((func, needs_bboxes))
        
        # 如果有其他可用的增强方法，则随机选择一种应用
        if available_augmentations:
            # 随机选择一种增强方法应用
            chosen_func, needs_bboxes = random.choice(available_augmentations)
            if needs_bboxes:  # 需要同时处理图像和标注的增强方法
                img_copy, dic_info_copy = chosen_func(img_copy, dic_info_copy)
            else:  # 只处理图像的增强方法
                img_copy = chosen_func(img_copy)
        
        return img_copy, dic_info_copy

# xml解析工具
class ToolHelper():
    # 从json文件中提取原始标定的信息
    def parse_json(self, path):
        with open(path) as f:
            json_data = json.load(f)
        return json_data

    # 对图片进行字符编码
    def img2str(self, img_name):
        with open(img_name, "rb") as f:
            base64_data = str(base64.b64encode(f.read()))
        match_pattern = re.compile(r'b\'(.*)\'')
        base64_data = match_pattern.match(base64_data).group(1)
        return base64_data

    # 保存图片结果
    def save_img(self, save_path, img):
        cv2.imwrite(save_path, img)

    # 保持json结果
    def save_json(self, file_name, save_folder, dic_info):
        with open(os.path.join(save_folder, file_name), 'w') as f:
            json.dump(dic_info, f, indent=2)


if __name__ == '__main__':

    need_aug_num = 8  # 每张图片需要增强的次数

    toolhelper = ToolHelper()  # 工具

    is_endwidth_dot = True  # 文件是否以.jpg或者png结尾

    dataAug = DataAugmentForObjectDetection()  # 数据增强工具类

    # 获取相关参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--source_img_json_path', type=str, default=r'E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\images_json')
    parser.add_argument('--save_img_json_path', type=str, default=r'E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\DTAT')
    args = parser.parse_args()
    source_img_json_path = args.source_img_json_path  # 图片和json文件原始位置
    save_img_json_path = args.save_img_json_path  # 图片增强结果保存文件

    # 如果保存文件夹不存在就创建
    if not os.path.exists(save_img_json_path):
        os.makedirs(save_img_json_path)

    for parent, _, files in os.walk(source_img_json_path):
        files.sort()  # 排序一下
        for file in files:
            if file.endswith(('jpg', 'png')):  # 如样本是其他格式，需要自行进行补充
                cnt = 0
                pic_path = os.path.join(parent, file)
                json_path = os.path.join(parent, file[:-4] + '.json')
                
                # 检查json文件是否存在
                if not os.path.exists(json_path):
                    print(f"警告: {json_path} 不存在，跳过 {file}")
                    continue
                    
                json_dic = toolhelper.parse_json(json_path)
                # 如果图片是有后缀的
                if is_endwidth_dot:
                    # 找到文件的最后名字
                    dot_index = file.rfind('.')
                    _file_prefix = file[:dot_index]  # 文件名的前缀
                    _file_suffix = file[dot_index:]  # 文件名的后缀
                img = cv2.imread(pic_path)
                
                if img is None:
                    print(f"警告: 无法读取图片 {pic_path}，跳过")
                    continue

                while cnt < need_aug_num:  # 继续增强
                    auged_img, json_info = dataAug.dataAugment(deepcopy(img), deepcopy(json_dic))
                    img_name = '{}_{}{}'.format(_file_prefix, cnt + 1, _file_suffix)  # 图片保存的信息
                    img_save_path = os.path.join(save_img_json_path, img_name)
                    toolhelper.save_img(img_save_path, auged_img)  # 保存增强图片

                    json_info['imagePath'] = img_name
                    base64_data = toolhelper.img2str(img_save_path)
                    json_info['imageData'] = base64_data
                    toolhelper.save_json('{}_{}.json'.format(_file_prefix, cnt + 1),
                                         save_img_json_path, json_info)  # 保存xml文件
                    print(img_name)
                    cnt += 1  # 继续增强下一张