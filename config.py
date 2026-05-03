# -*- coding: utf-8 -*-
"""
项目配置文件
包含所有超参数、路径设置和常量定义
"""

import os

# ==================== 路径配置 ====================
# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 模型保存路径
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "cifar10_cnn_model.h5")

# 训练历史保存路径
HISTORY_DIR = os.path.join(PROJECT_ROOT, "history")
HISTORY_PATH = os.path.join(HISTORY_DIR, "training_history.pkl")

# 数据保存路径
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TEST_DATA_PATH = os.path.join(DATA_DIR, "test_data.npz")

# 示例图片保存路径
EXAMPLES_DIR = os.path.join(PROJECT_ROOT, "examples")

# ==================== CIFAR-10 数据集配置 ====================
# 类别名称
CIFAR10_CLASSES = [
    "airplane",  # 飞机
    "automobile",  # 汽车
    "bird",  # 鸟
    "cat",  # 猫
    "deer",  # 鹿
    "dog",  # 狗
    "frog",  # 青蛙
    "horse",  # 马
    "ship",  # 船
    "truck"  # 卡车
]

# 类别数量
NUM_CLASSES = 10

# 图像尺寸
IMAGE_WIDTH = 32
IMAGE_HEIGHT = 32
IMAGE_CHANNELS = 3

# 像素值归一化范围
PIXEL_NORMALIZATION = 255.0

# ==================== 模型训练配置 ====================
# 训练轮数
EPOCHS = 50

# 批次大小
BATCH_SIZE = 64

# 验证集比例
VALIDATION_SPLIT = 0.1

# 学习率
LEARNING_RATE = 0.001

# 优化器
OPTIMIZER = "adam"

# 损失函数
LOSS_FUNCTION = "categorical_crossentropy"

# 评估指标
METRICS = ["accuracy"]

# ==================== 数据增强配置 ====================
# 是否使用数据增强
USE_DATA_AUGMENTATION = True

# 数据增强参数
DATA_AUGMENTATION_PARAMS = {
    "rotation_range": 15,  # 随机旋转角度范围
    "width_shift_range": 0.1,  # 水平平移范围
    "height_shift_range": 0.1,  # 垂直平移范围
    "horizontal_flip": True,  # 随机水平翻转
    "zoom_range": 0.1,  # 随机缩放范围
}

# ==================== 早停配置 ====================
# 是否使用早停
USE_EARLY_STOPPING = True

# 早停参数
EARLY_STOPPING_PARAMS = {
    "monitor": "val_loss",  # 监控的指标
    "patience": 10,  # 容忍的轮数
    "verbose": 1,  # 日志详细程度
    "restore_best_weights": True,  # 恢复最佳权重
}

# ==================== 模型保存配置 ====================
# 是否保存最佳模型
SAVE_BEST_MODEL = True

# 模型检查点参数
MODEL_CHECKPOINT_PARAMS = {
    "monitor": "val_accuracy",  # 监控的指标
    "verbose": 1,  # 日志详细程度
    "save_best_only": True,  # 只保存最佳模型
    "mode": "max",  # 最大化监控指标
}

# ==================== Streamlit 应用配置 ====================
# 应用标题
APP_TITLE = "CIFAR-10 图像分类器"

# 应用副标题
APP_SUBTITLE = "基于卷积神经网络的图像识别系统"

# 页面布局
PAGE_LAYOUT = "wide"

# 侧边栏状态
SIDEBAR_STATE = "expanded"

# 示例图片数量
NUM_EXAMPLES = 10

# 置信度阈值
CONFIDENCE_THRESHOLD = 0.0

# ==================== 可视化配置 ====================
# 图表风格
PLOT_STYLE = "seaborn-v0_8"

# 颜色映射
COLORMAP = "viridis"

# 字体大小
FONT_SIZE = 12

# 图表尺寸
FIGSIZE = (10, 6)

# ==================== 创建必要的目录 ====================
def create_directories():
    """
    创建项目所需的所有目录
    """
    directories = [
        MODEL_DIR,
        HISTORY_DIR,
        DATA_DIR,
        EXAMPLES_DIR
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"创建目录: {directory}")

# 自动创建目录
if __name__ == "__main__":
    create_directories()
