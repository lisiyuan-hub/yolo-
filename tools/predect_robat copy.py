from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path
import math

# 初始化YOLO模型
model = YOLO(r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\runs\train\exp3_labelme_4data\weights\best.pt")

# 输出目录
out_dir = Path("runs/detect/annotated_counts1")
out_dir.mkdir(parents=True, exist_ok=True)

# 全局统计数据
global_stats = {"total_count": {}, "total_ratio": {}}

# 打开一个txt文件，用于记录所有图片的统计信息
stats_txt_path = out_dir / "all_images_statistics.txt"
with open(stats_txt_path, "w") as stats_file:
    stats_file.write("Image Statistics:\n\n")

# 处理每张图片
results = model.predict(
    source=r"E:\Deepleraning\yoloV8\ultralytics-8.3.163\ultralytics\assets",
    stream=True,
    conf=0.5,
)

def calculate_angle(box_coords):
    """
    计算边界框与水平线的夹角
    box_coords: [x1, y1, x2, y2]
    返回角度值（度）
    """
    x1, y1, x2, y2 = box_coords
    width = x2 - x1
    height = y2 - y1
    
    # 计算角度（弧度转角度）
    angle_rad = math.atan2(height, width)
    angle_deg = math.degrees(angle_rad)
    
    return angle_deg

for idx, result in enumerate(results):
    # 获取图像并绘制检测框
    img = result.plot()
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 提取类别并统计
    cls_attr = getattr(result.boxes, "cls", None)
    boxes_attr = getattr(result.boxes, "xyxy", None)
    
    if cls_attr is None:
        classes = np.array([], dtype=int)
    else:
        try:
            classes = cls_attr.cpu().numpy().astype(int)
        except Exception:
            classes = np.array(cls_attr).astype(int)
            
    # 获取边界框坐标
    if boxes_attr is not None:
        try:
            boxes = boxes_attr.cpu().numpy()
        except Exception:
            boxes = np.array(boxes_attr)
    else:
        boxes = np.empty((0, 4))

    names = getattr(model, "names", None) or {}
    name_to_idx = {str(v): k for k, v in names.items()} if isinstance(names, dict) else {}

    # 初始化当前图片的统计信息
    current_stats = {}
    total_objects = len(classes)
    
    for class_name, class_id in name_to_idx.items():
        count = int((classes == class_id).sum())
        ratio = (count / total_objects * 100) if total_objects > 0 else 0
        current_stats[class_name] = {"count": count, "ratio": ratio}

        # 更新全局统计
        if class_name not in global_stats["total_count"]:
            global_stats["total_count"][class_name] = 0
            global_stats["total_ratio"][class_name] = 0
        global_stats["total_count"][class_name] += count

    # 在左上角绘制表格
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 1
    pad = 6
    line_height = 25
    x_start, y_start = 10, 10

    # 表格标题
    title_color = (0, 0, 0)  # 黑色
    
    # 绘制表格背景（包括标题区域）
    table_width = 300
    table_height = (len(current_stats) + 2) * line_height
    cv2.rectangle(img_bgr, (x_start - pad, y_start - pad), (x_start + table_width + pad, y_start + table_height + pad), (255, 255, 255), -1)
    
    # 绘制表头背景（稍作区分）
    cv2.rectangle(img_bgr, (x_start - pad, y_start - pad), 
                (x_start + table_width + pad, y_start + line_height + pad), (240, 240, 240), -1)

    # 绘制标题文字
    cv2.putText(img_bgr, "Class", (x_start, y_start + line_height - 5), font, scale, title_color, thickness, cv2.LINE_AA)
    cv2.putText(img_bgr, "Count", (x_start + 100, y_start + line_height - 5), font, scale, title_color, thickness, cv2.LINE_AA)
    cv2.putText(img_bgr, "Ratio (%)", (x_start + 200, y_start + line_height - 5), font, scale, title_color, thickness, cv2.LINE_AA)

    # 绘制横向分隔线
    line_color = (0, 0, 0)  # 黑色线条
    cv2.line(img_bgr, (x_start - pad, y_start + line_height + pad//2), 
            (x_start + table_width + pad, y_start + line_height + pad//2), line_color, 1)
    
    # 绘制表格内容
    text_color = (0, 0, 0)  # 黑色文字
    for i, (class_name, stats) in enumerate(current_stats.items()):
        y_pos = y_start + (i + 2) * line_height - 5
        cv2.putText(img_bgr, class_name, (x_start, y_pos), font, scale, text_color, thickness, cv2.LINE_AA)
        cv2.putText(img_bgr, str(stats["count"]), (x_start + 100, y_pos), font, scale, text_color, thickness, cv2.LINE_AA)
        cv2.putText(img_bgr, f"{stats['ratio']:.1f}", (x_start + 200, y_pos), font, scale, text_color, thickness, cv2.LINE_AA)
        
        # 绘制行分隔线
        if i < len(current_stats) - 1:  # 不绘制最后一行的分隔线
            cv2.line(img_bgr, (x_start - pad, y_pos + 10), 
                    (x_start + table_width + pad, y_pos + 10), line_color, 1)

    # 绘制纵向分隔线
    cv2.line(img_bgr, (x_start + 90, y_start + pad//2), 
            (x_start + 90, y_start + table_height + pad), line_color, 1)
    cv2.line(img_bgr, (x_start + 190, y_start + pad//2), 
            (x_start + 190, y_start + table_height + pad), line_color, 1)

    # 绘制表格边框
    cv2.rectangle(img_bgr, (x_start - pad, y_start - pad), (x_start + table_width + pad, y_start + table_height + pad), (0, 0, 0), 1)
    
    # 在图像上绘制每个检测物体的角度信息
    for i in range(len(classes)):
        if len(boxes) > i:  # 确保索引有效
            class_id = int(classes[i])
            # 获取类别名称
            class_name = ""
            for name, idx in name_to_idx.items():
                if idx == class_id:
                    class_name = name
                    break
            if not class_name:
                class_name = f"Class_{class_id}"
                
            box_coords = boxes[i]
            angle = calculate_angle(box_coords)
            
            # 在检测框上方显示角度
            x1, y1, x2, y2 = map(int, box_coords)
            # 将角度信息显示在边界框顶部中央位置
            text_position = (x1, y1 - 10)  # 在框上方显示
            
            # 显示角度文本
            angle_text = f"{class_name}: {abs(angle):.1f}°"
            cv2.putText(img_bgr, angle_text, text_position, font, scale, (0, 255, 0), thickness, cv2.LINE_AA)

    # 保存带计数的图片
    src_path = getattr(result, "path", None)
    save_name = Path(src_path).name if src_path else f"{idx:04d}.jpg"
    cv2.imwrite(str(out_dir / save_name), img_bgr)

    # 实时显示，按 q 退出
    cv2.imshow("YOLO Annotated", img_bgr)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    # 将当前图片的统计信息写入txt文件
    with open(stats_txt_path, "a") as stats_file:
        stats_file.write(f"Image: {save_name}\n")
        for class_name, stats in current_stats.items():
            stats_file.write(f"  {class_name}: Count={stats['count']}, Ratio={stats['ratio']:.1f}%\n")
        stats_file.write("\n")

# 计算全局比例并写入txt文件
with open(stats_txt_path, "a") as stats_file:
    stats_file.write("Global Statistics:\n")
    total_objects_global = sum(global_stats["total_count"].values())
    for class_name, total_count in global_stats["total_count"].items():
        total_ratio = (total_count / total_objects_global * 100) if total_objects_global > 0 else 0
        stats_file.write(f"  {class_name}: Total Count={total_count}, Total Ratio={total_ratio:.1f}%\n")

cv2.destroyAllWindows()

print(f"处理完成！结果已保存至: {out_dir}")