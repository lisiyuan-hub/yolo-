# ...existing code...
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def _make_output_dir(experiment_names, base_out="runs/pictures"):
    # 生成安全目录名，例如: competes_exp1_exp2
    joined = "_".join(experiment_names)
    safe = re.sub(r"[^\w\-\.]+", "_", joined)
    folder = f"competes_{safe}"
    out_dir = os.path.join(base_out, folder)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def clean_column_names(df):
    """清理列名，去除前后空格"""
    df.columns = [col.strip() for col in df.columns]
    return df


def debug_column_data(df, column_name, experiment_name):
    """调试列数据，打印统计信息"""
    if column_name in df.columns:
        col_data = df[column_name]
        print(f"\n{experiment_name} - {column_name}:")
        print(f"  数据类型: {col_data.dtype}")
        print(f"  数据形状: {col_data.shape}")
        
        # 尝试转换为数值型数据
        try:
            numeric_data = pd.to_numeric(col_data, errors='coerce')
            non_null_count = numeric_data.count()
            print(f"  非空值数量: {non_null_count}")
            if non_null_count > 0:
                print(f"  范围: {numeric_data.min():.6f} ~ {numeric_data.max():.6f}")
                print(f"  均值: {numeric_data.mean():.6f}")
                nan_count = numeric_data.isnull().sum()
                if nan_count > 0:
                    print(f"  无法转换为数值的记录数量: {nan_count}")
        except Exception as e:
            print(f"  数据转换错误: {e}")
            # 显示前几条原始数据
            print(f"  前5条数据示例: {col_data.head().tolist()}")
    else:
        print(f"\n{experiment_name} - 列 '{column_name}' 不存在!")
        print(f"  可用列名: {list(df.columns)}")


def safe_to_numeric(series):
    """安全地将序列转换为数值型"""
    if series.dtype == 'object':
        # 尝试多种转换方式
        try:
            # 首先尝试直接转换
            numeric_series = pd.to_numeric(series, errors='coerce')
            return numeric_series
        except:
            # 如果包含百分比格式，尝试移除%
            try:
                cleaned_series = series.astype(str).str.replace('%', '').str.replace(',', '')
                numeric_series = pd.to_numeric(cleaned_series, errors='coerce')
                return numeric_series
            except:
                # 最后尝试手动解析
                numeric_values = []
                for val in series:
                    try:
                        if isinstance(val, str):
                            val = val.replace('%', '').replace(',', '')
                        numeric_values.append(float(val))
                    except:
                        numeric_values.append(np.nan)
                return pd.Series(numeric_values)
    else:
        return series


def plot_metrics_and_loss(experiment_names, metrics_info, loss_info, metrics_subplot_layout,
                          loss_subplot_layout, metrics_figure_size=(16, 12), loss_figure_size=(18, 10), 
                          base_directory='runs/train'):
    out_dir = _make_output_dir(experiment_names)  # 新建输出目录

    # 设置与目标图片完全一致的样式
    plt.style.use('default')  # 使用默认样式作为基础
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',  # 现代字体
        'font.size': 10,
        'axes.linewidth': 1.0,
        'lines.linewidth': 1.5,  # 与图片中线条宽度匹配
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'legend.fontsize': 9,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
    })

    # Debug: 检查文件和列名
    print("=== 数据检查 ===")
    all_data = {}
    for name in experiment_names:
        file_path = os.path.join(base_directory, name, 'results.csv')
        if not os.path.exists(file_path):
            print(f"警告: 文件不存在 {file_path}")
            continue
            
        try:
            data = pd.read_csv(file_path)
            data = clean_column_names(data)  # 清理列名
            all_data[name] = data
            print(f"\n{name} 数据形状: {data.shape}")
            print(f"列名: {list(data.columns)}")
        except Exception as e:
            print(f"错误: 无法读取 {file_path}: {e}")
            continue

    # 定义与图片中颜色一致的颜色调色板（确保每条折线颜色不同）
    colors = [
        '#1F77B4',  # 蓝色
        '#FF7F0E',  # 橙色
        '#2CA02C',  # 绿色
        '#98DF82',  # 浅绿色
        '#D62728',  # 红色
        '#8C8C8C',  # 灰色
        '#FF9896',  # 浅红色
        '#F7B731',  # 黄色
    ]
    
    # Plot metrics - 完全复制图片中的样式
    fig, axes = plt.subplots(*metrics_subplot_layout, figsize=metrics_figure_size)
    fig.suptitle('Model Performance Metrics Comparison', fontsize=14, fontweight='bold', y=0.96)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    for i, (metric_name, title) in enumerate(metrics_info):
        ax = axes[i]
        any_data_plotted = False
        
        for j, name in enumerate(experiment_names):
            if name not in all_data:
                continue
                
            data = all_data[name]
            color = colors[j % len(colors)]
            
            if metric_name in data.columns:
                col_data = data[metric_name]
                # 安全地转换为数值型
                numeric_data = safe_to_numeric(col_data)
                
                # 处理NaN值
                if numeric_data.isnull().any():
                    numeric_data = numeric_data.fillna(method='ffill').fillna(0)
                
                # 移除无穷大值
                numeric_data = numeric_data.replace([np.inf, -np.inf], np.nan)
                if numeric_data.isnull().any():
                    numeric_data = numeric_data.fillna(method='ffill').fillna(0)
                
                if len(numeric_data) > 0:
                    epochs = range(len(numeric_data))
                    
                    # 绘制平滑的主线条（与图片中完全一致）
                    ax.plot(epochs, numeric_data, 
                           color=color, linewidth=1.5, alpha=1.0,
                           solid_capstyle='round', solid_joinstyle='round')
                    
                    any_data_plotted = True
            else:
                # 尝试模糊匹配列名
                possible_columns = [col for col in data.columns if metric_name.replace('/', '_') in col or 
                                   metric_name.replace('(', '').replace(')', '') in col or
                                   metric_name.replace('-', '_') in col]
                if possible_columns:
                    print(f"提示: '{metric_name}' 可能对应列 {possible_columns}")
        
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Value', fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='normal', pad=10)
        
        if any_data_plotted:
            legend = ax.legend(experiment_names, loc='lower right', frameon=False, fancybox=False, shadow=False)
            ax.grid(True, alpha=0.3, linewidth=0.5, linestyle='-')
            
            # 设置坐标轴样式（与图片中一致）
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1.0)
            ax.spines['bottom'].set_linewidth(1.0)
            
            # 自动调整Y轴范围
            ylim = ax.get_ylim()
            y_range = ylim[1] - ylim[0]
            if y_range < 0.15 and y_range > 0:
                margin = 0.04
                ax.set_ylim(max(0, ylim[0]-margin), min(1, ylim[1]+margin))
        else:
            ax.text(0.5, 0.5, 'No Valid Data', horizontalalignment='center', 
                   verticalalignment='center', transform=ax.transAxes, 
                   fontsize=10, alpha=0.7, style='italic')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    metrics_filename = os.path.join(out_dir, 'metrics_curves.png')
    plt.savefig(metrics_filename, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    plt.show()

    # Plot loss - 完全复制图片中的样式
    fig, axes = plt.subplots(*loss_subplot_layout, figsize=loss_figure_size)
    fig.suptitle('Model Training & Validation Loss Comparison', fontsize=14, fontweight='bold', y=0.96)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    for i, (loss_name, title) in enumerate(loss_info):
        ax = axes[i]
        any_data_plotted = False
        
        for j, name in enumerate(experiment_names):
            if name not in all_data:
                continue
                
            data = all_data[name]
            color = colors[j % len(colors)]
            
            if loss_name in data.columns:
                col_data = data[loss_name]
                # 安全地转换为数值型
                numeric_data = safe_to_numeric(col_data)
                
                # 处理NaN值和无穷大值
                numeric_data = numeric_data.replace([np.inf, -np.inf], np.nan)
                if numeric_data.isnull().any():
                    numeric_data = numeric_data.fillna(method='ffill').fillna(0)
                
                if len(numeric_data) > 0:
                    epochs = range(len(numeric_data))
                    
                    # 绘制平滑的主线条（与图片中完全一致）
                    ax.plot(epochs, numeric_data, 
                           color=color, linewidth=1.5, alpha=1.0,
                           solid_capstyle='round', solid_joinstyle='round')
                    
                    any_data_plotted = True
        
        ax.set_xlabel('Epoch', fontsize=10)
        ax.set_ylabel('Loss', fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='normal', pad=10)
        
        if any_data_plotted:
            legend = ax.legend(experiment_names, loc='lower right', frameon=False, fancybox=False, shadow=False)
            ax.grid(True, alpha=0.3, linewidth=0.5, linestyle='-')
            
            # 设置坐标轴样式（与图片中一致）
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(1.0)
            ax.spines['bottom'].set_linewidth(1.0)
            
        else:
            ax.text(0.5, 0.5, 'No Valid Data', horizontalalignment='center', 
                   verticalalignment='center', transform=ax.transAxes, 
                   fontsize=10, alpha=0.7, style='italic')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    loss_filename = os.path.join(out_dir, 'loss_curves.png')
    plt.savefig(loss_filename, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.show()

    print(f"Saved metrics -> {metrics_filename}")
    print(f"Saved loss -> {loss_filename}")
    return metrics_filename, loss_filename


# 诊断代码 - 查看实际的CSV列名
def diagnose_csv_files(experiment_names, base_directory='runs/train'):
    """诊断CSV文件的实际列名"""
    print("=== CSV文件诊断 ===")
    for name in experiment_names:
        file_path = os.path.join(base_directory, name, 'results.csv')
        if os.path.exists(file_path):
            try:
                data = pd.read_csv(file_path, nrows=5)  # 只读取前5行
                print(f"\n{name}:")
                print(f"  文件路径: {file_path}")
                print(f"  数据形状: {data.shape}")
                print("  列名及数据类型:")
                for i, (col, dtype) in enumerate(zip(data.columns, data.dtypes)):
                    print(f"    {i}: '{col}' ({dtype})")
                    # 显示前几个值
                    sample_values = data[col].head(3).tolist()
                    print(f"       样本值: {sample_values}")
            except Exception as e:
                print(f"  错误读取 {file_path}: {e}")
        else:
            print(f"  文件不存在: {file_path}")


# Metrics to plot - 更新列名为更常见的格式
metrics_info = [
    ('metrics/precision(B)', 'Precision'),
    ('metrics/recall(B)', 'Recall'),
    ('metrics/mAP50(B)', 'mAP at IoU=0.5'),
    ('metrics/mAP50-95(B)', 'mAP for IoU Range 0.5-0.95')
]

# Loss to plot
loss_info = [
    ('train/box_loss', 'Training Box Loss'),
    ('train/cls_loss', 'Training Classification Loss'),
    ('train/dfl_loss', 'Training DFL Loss'),
    ('val/box_loss', 'Validation Box Loss'),
    ('val/cls_loss', 'Validation Classification Loss'),
    ('val/dfl_loss', 'Validation DFL Loss')
]

# 首先运行诊断
diagnose_csv_files(['exp4_labeling_6data', 'exp5_labelme','exp2_labelme_5data','exp3_labelme_8data'])

# Plot the metrics and loss from multiple experiments
try:
    metrics_filename, loss_filename = plot_metrics_and_loss(
        experiment_names=['exp4_labeling_6data', 'exp5_labelme','exp2_labelme_5data','exp3_labelme_8data'],
        metrics_info=metrics_info,
        loss_info=loss_info,
        metrics_subplot_layout=(2, 2),
        loss_subplot_layout=(2, 3)
    )
except Exception as e:
    print(f"绘图过程中出现错误: {e}")
    import traceback
    traceback.print_exc()
    print("请检查控制台输出的调试信息")
# ...existing code...