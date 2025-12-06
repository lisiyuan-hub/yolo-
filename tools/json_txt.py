# ...existing code...
import json
import os
from tqdm import tqdm

def convert_label_json(json_dir, save_dir, classes):
    # 支持传入列表或以逗号分隔的字符串
    if isinstance(classes, str):
        classes = [c.strip() for c in classes.split(',') if c.strip()]
    os.makedirs(save_dir, exist_ok=True)

    if not os.path.isdir(json_dir):
        print(f"json_dir 不存在: {json_dir}")
        return

    json_paths = [f for f in os.listdir(json_dir) if f.lower().endswith('.json')]
    if not json_paths:
        print("未找到 .json 文件，路径:", json_dir)
        return

    for json_path in tqdm(json_paths, desc="Converting"):
        path = os.path.join(json_dir, json_path)
        try:
            with open(path, 'r', encoding='utf-8') as load_f:
                json_dict = json.load(load_f)
        except Exception as e:
            print(f"读取 JSON 失败 {json_path}: {e}")
            continue

        h = json_dict.get('imageHeight') or json_dict.get('height')
        w = json_dict.get('imageWidth') or json_dict.get('width')
        if not h or not w:
            print(f"缺少 imageWidth/imageHeight: {json_path}")
            continue

        txt_path = os.path.join(save_dir, os.path.splitext(json_path)[0] + '.txt')
        try:
            with open(txt_path, 'w', encoding='utf-8') as txt_file:
                for shape_dict in json_dict.get('shapes', []):
                    label = shape_dict.get('label')
                    if label not in classes:
                        print(f"未在 classes 中找到标签 {label}（文件: {json_path}）")
                        continue
                    label_index = classes.index(label)
                    points = shape_dict.get('points', [])
                    # 归一化并格式化为浮点数字符串
                    points_nor_list = [f"{p[0]/w:.6f} {p[1]/h:.6f}" for p in points]
                    txt_file.write(f"{label_index} {' '.join(points_nor_list)}\n")
        except Exception as e:
            print(f"写入 TXT 失败 {txt_path}: {e}")

if __name__ == "__main__":
    # 示例调用：将 classes 改为你的标签列表或用逗号分隔的字符串
    json_dir = r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\json"
    save_dir = r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\datasets\robat_seg copy\labels"
    classes = "2,1"
    convert_label_json(json_dir, save_dir, classes)
# ...existing code...