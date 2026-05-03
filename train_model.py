# -*- coding: utf-8 -*-
"""
CIFAR-10 CNN 模型训练脚本
使用 Keras 构建卷积神经网络并在 CIFAR-10 数据集上进行训练
"""

import numpy as np
import pickle
import os
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
    BatchNormalization, Activation
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 导入配置文件
import config

def load_and_preprocess_data():
    """
    加载并预处理 CIFAR-10 数据集
    
    步骤:
    1. 从 Keras 内置数据集加载 CIFAR-10
    2. 归一化像素值到 [0, 1] 范围
    3. 对标签进行 one-hot 编码
    4. 打印数据集基本信息
    
    返回:
        tuple: (x_train, y_train, x_test, y_test)
            - x_train: 训练集图像 (50000, 32, 32, 3)
            - y_train: 训练集标签 (50000, 10)
            - x_test: 测试集图像 (10000, 32, 32, 3)
            - y_test: 测试集标签 (10000, 10)
    """
    print("="*60)
    print("正在加载 CIFAR-10 数据集...")
    print("="*60)
    
    # 从 Keras 加载 CIFAR-10 数据集
    # 数据集包含 50000 张训练图像和 10000 张测试图像
    # 每张图像大小为 32x32 像素，3 个颜色通道 (RGB)
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    
    # 打印数据集形状信息
    print(f"训练集图像形状: {x_train.shape}")
    print(f"训练集标签形状: {y_train.shape}")
    print(f"测试集图像形状: {x_test.shape}")
    print(f"测试集标签形状: {y_test.shape}")
    
    # 像素值归一化
    # 将像素值从 [0, 255] 范围缩放到 [0, 1] 范围
    # 这有助于加速模型收敛并提高训练稳定性
    x_train = x_train.astype("float32") / config.PIXEL_NORMALIZATION
    x_test = x_test.astype("float32") / config.PIXEL_NORMALIZATION
    
    # 对标签进行 one-hot 编码
    # 将类别标签从整数 (0-9) 转换为 one-hot 向量
    # 例如: 类别 3 变为 [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    # 这是多分类问题的标准处理方式
    y_train = to_categorical(y_train, config.NUM_CLASSES)
    y_test = to_categorical(y_test, config.NUM_CLASSES)
    
    print(f"\n数据预处理完成!")
    print(f"像素值归一化到 [0, 1] 范围")
    print(f"标签已转换为 one-hot 编码")
    
    return x_train, y_train, x_test, y_test

def build_cnn_model():
    """
    构建卷积神经网络模型
    
    模型架构:
    - 输入层: 32x32x3 的 RGB 图像
    - 卷积块 1: 2 个卷积层 + 最大池化 + 批量归一化 + Dropout
    - 卷积块 2: 2 个卷积层 + 最大池化 + 批量归一化 + Dropout
    - 卷积块 3: 2 个卷积层 + 最大池化 + 批量归一化 + Dropout
    - 全连接层: 展平 + 全连接层 + Dropout
    - 输出层: 10 个类别的 softmax 分类
    
    设计思路:
    1. 使用 3x3 的卷积核，这是最常用的尺寸
    2. 每次卷积后使用 ReLU 激活函数引入非线性
    3. 使用批量归一化加速训练并防止梯度消失/爆炸
    4. 使用最大池化降低空间维度，减少计算量
    5. 使用 Dropout 防止过拟合
    6. 逐步增加卷积核数量 (32 -> 64 -> 128)，提取更复杂的特征
    
    返回:
        keras.Model: 编译好的 CNN 模型
    """
    print("\n" + "="*60)
    print("正在构建卷积神经网络模型...")
    print("="*60)
    
    # 创建顺序模型
    # 顺序模型是多个网络层的线性堆叠
    model = Sequential()
    
    # ==================== 第一个卷积块 ====================
    # 卷积层 1: 32 个 3x3 的卷积核
    # input_shape=(32, 32, 3) 表示输入是 32x32 像素的 RGB 图像
    # padding='same' 表示使用零填充，保持输入尺寸不变
    model.add(Conv2D(32, (3, 3), padding='same', 
                     input_shape=(config.IMAGE_WIDTH, config.IMAGE_HEIGHT, config.IMAGE_CHANNELS)))
    model.add(Activation('relu'))  # ReLU 激活函数: max(0, x)
    model.add(BatchNormalization())  # 批量归一化，稳定训练过程
    
    # 卷积层 2: 32 个 3x3 的卷积核
    model.add(Conv2D(32, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(BatchNormalization())
    
    # 最大池化层: 2x2 的池化窗口
    # 将特征图尺寸减半，减少计算量，同时保留重要特征
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # Dropout 层: 随机丢弃 25% 的神经元
    # 防止过拟合，提高模型泛化能力
    model.add(Dropout(0.25))
    
    # ==================== 第二个卷积块 ====================
    # 卷积层 3: 64 个 3x3 的卷积核
    # 增加卷积核数量，提取更复杂的特征
    model.add(Conv2D(64, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(BatchNormalization())
    
    # 卷积层 4: 64 个 3x3 的卷积核
    model.add(Conv2D(64, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(BatchNormalization())
    
    # 最大池化层
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # Dropout 层
    model.add(Dropout(0.3))
    
    # ==================== 第三个卷积块 ====================
    # 卷积层 5: 128 个 3x3 的卷积核
    # 进一步增加卷积核数量，提取更高级的特征
    model.add(Conv2D(128, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(BatchNormalization())
    
    # 卷积层 6: 128 个 3x3 的卷积核
    model.add(Conv2D(128, (3, 3), padding='same'))
    model.add(Activation('relu'))
    model.add(BatchNormalization())
    
    # 最大池化层
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # Dropout 层
    model.add(Dropout(0.4))
    
    # ==================== 全连接层 ====================
    # 展平层: 将多维特征图转换为一维向量
    # 3 个池化层后，特征图尺寸为 4x4x128 = 2048
    model.add(Flatten())
    
    # 全连接层 1: 512 个神经元
    model.add(Dense(512))
    model.add(Activation('relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    # 输出层: 10 个神经元，对应 10 个类别
    # 使用 softmax 激活函数，将输出转换为概率分布
    # 所有输出值的和为 1，每个值表示属于对应类别的概率
    model.add(Dense(config.NUM_CLASSES))
    model.add(Activation('softmax'))
    
    # ==================== 编译模型 ====================
    # 优化器: Adam (自适应矩估计)
    # Adam 结合了 AdaGrad 和 RMSProp 的优点，是目前最常用的优化器之一
    optimizer = Adam(learning_rate=config.LEARNING_RATE)
    
    # 编译模型
    # 损失函数: categorical_crossentropy (多分类交叉熵)
    # 适用于 one-hot 编码的多分类问题
    model.compile(
        optimizer=optimizer,
        loss=config.LOSS_FUNCTION,
        metrics=config.METRICS
    )
    
    # 打印模型结构
    print("\n模型结构:")
    model.summary()
    
    return model

def create_data_generator():
    """
    创建数据生成器，用于数据增强
    
    数据增强是通过对训练图像进行随机变换来扩充数据集的技术
    可以有效防止过拟合，提高模型的泛化能力
    
    增强方式:
    1. 随机旋转: 最多旋转 15 度
    2. 随机平移: 水平和垂直方向最多平移 10%
    3. 随机翻转: 水平翻转
    4. 随机缩放: 最多缩放 10%
    
    返回:
        ImageDataGenerator: 配置好的数据生成器
    """
    if config.USE_DATA_AUGMENTATION:
        print("\n" + "="*60)
        print("正在配置数据增强...")
        print("="*60)
        print(f"启用数据增强:")
        print(f"  - 随机旋转: ±{config.DATA_AUGMENTATION_PARAMS['rotation_range']}°")
        print(f"  - 水平平移: ±{config.DATA_AUGMENTATION_PARAMS['width_shift_range']*100}%")
        print(f"  - 垂直平移: ±{config.DATA_AUGMENTATION_PARAMS['height_shift_range']*100}%")
        print(f"  - 水平翻转: {config.DATA_AUGMENTATION_PARAMS['horizontal_flip']}")
        print(f"  - 随机缩放: ±{config.DATA_AUGMENTATION_PARAMS['zoom_range']*100}%")
        
        # 创建数据生成器
        datagen = ImageDataGenerator(**config.DATA_AUGMENTATION_PARAMS)
        return datagen
    else:
        print("\n数据增强已禁用")
        return None

def create_callbacks():
    """
    创建训练回调函数
    
    回调函数是在训练过程中执行的特殊函数
    可以用于:
    1. 早停: 当验证损失不再下降时停止训练，防止过拟合
    2. 模型检查点: 保存训练过程中的最佳模型
    
    返回:
        list: 回调函数列表
    """
    callbacks = []
    
    # 早停回调
    if config.USE_EARLY_STOPPING:
        early_stopping = EarlyStopping(**config.EARLY_STOPPING_PARAMS)
        callbacks.append(early_stopping)
        print(f"\n启用早停:")
        print(f"  - 监控指标: {config.EARLY_STOPPING_PARAMS['monitor']}")
        print(f"  - 容忍轮数: {config.EARLY_STOPPING_PARAMS['patience']}")
    
    # 模型检查点回调
    if config.SAVE_BEST_MODEL:
        # 确保模型目录存在
        os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
        
        model_checkpoint = ModelCheckpoint(
            config.MODEL_PATH,
            **config.MODEL_CHECKPOINT_PARAMS
        )
        callbacks.append(model_checkpoint)
        print(f"\n启用模型检查点:")
        print(f"  - 监控指标: {config.MODEL_CHECKPOINT_PARAMS['monitor']}")
        print(f"  - 保存路径: {config.MODEL_PATH}")
    
    return callbacks

def train_model(model, x_train, y_train, x_test, y_test, datagen):
    """
    训练模型
    
    步骤:
    1. 创建回调函数
    2. 根据是否使用数据增强选择训练方式
    3. 执行训练过程
    4. 返回训练历史
    
    参数:
        model: 要训练的模型
        x_train: 训练集图像
        y_train: 训练集标签
        x_test: 测试集图像
        y_test: 测试集标签
        datagen: 数据生成器 (如果启用数据增强)
    
    返回:
        History: Keras 训练历史对象，包含训练过程中的指标变化
    """
    print("\n" + "="*60)
    print("开始训练模型...")
    print("="*60)
    print(f"训练轮数: {config.EPOCHS}")
    print(f"批次大小: {config.BATCH_SIZE}")
    print(f"验证集比例: {config.VALIDATION_SPLIT}")
    
    # 创建回调函数
    callbacks = create_callbacks()
    
    # 根据是否使用数据增强选择训练方式
    if datagen is not None:
        # 使用数据增强训练
        # 数据生成器会在每个 epoch 生成增强后的图像
        print("\n使用数据增强进行训练...")
        
        # 计算每个 epoch 的步数
        steps_per_epoch = x_train.shape[0] // config.BATCH_SIZE
        
        # 使用 fit_generator 进行训练 (Keras 2.1+ 也支持直接传入生成器)
        history = model.fit(
            datagen.flow(x_train, y_train, batch_size=config.BATCH_SIZE),
            steps_per_epoch=steps_per_epoch,
            epochs=config.EPOCHS,
            validation_data=(x_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
    else:
        # 不使用数据增强训练
        print("\n不使用数据增强进行训练...")
        
        history = model.fit(
            x_train, y_train,
            batch_size=config.BATCH_SIZE,
            epochs=config.EPOCHS,
            validation_data=(x_test, y_test),
            callbacks=callbacks,
            verbose=1,
            validation_split=config.VALIDATION_SPLIT
        )
    
    print("\n模型训练完成!")
    return history

def evaluate_model(model, x_test, y_test):
    """
    评估模型性能
    
    步骤:
    1. 在测试集上评估模型
    2. 生成分类报告 (精确率、召回率、F1 值)
    3. 生成混淆矩阵
    4. 保存评估结果
    
    参数:
        model: 已训练的模型
        x_test: 测试集图像
        y_test: 测试集标签
    """
    print("\n" + "="*60)
    print("正在评估模型性能...")
    print("="*60)
    
    # 在测试集上评估模型
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=1)
    print(f"\n测试集损失: {test_loss:.4f}")
    print(f"测试集准确率: {test_acc:.4f} ({test_acc*100:.2f}%)")
    
    # 预测测试集
    # y_pred 是概率分布，形状为 (10000, 10)
    y_pred = model.predict(x_test, verbose=0)
    
    # 将概率分布转换为类别标签
    # argmax 返回概率最大的索引，形状为 (10000,)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # 生成分类报告
    # 包含每个类别的精确率、召回率、F1 值和支持样本数
    print("\n" + "-"*60)
    print("分类报告:")
    print("-"*60)
    print(classification_report(
        y_true_classes, 
        y_pred_classes, 
        target_names=config.CIFAR10_CLASSES
    ))
    
    # 生成混淆矩阵
    # 混淆矩阵显示了真实类别与预测类别的对应关系
    # 对角线元素表示正确预测的数量
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    
    print("\n混淆矩阵:")
    print(cm)
    
    # 可视化混淆矩阵
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=config.CIFAR10_CLASSES,
        yticklabels=config.CIFAR10_CLASSES
    )
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    
    # 保存混淆矩阵图
    cm_path = os.path.join(config.HISTORY_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"\n混淆矩阵图已保存: {cm_path}")
    plt.close()

def save_history(history):
    """
    保存训练历史
    
    训练历史包含每个 epoch 的训练损失、验证损失、训练准确率、验证准确率
    这些数据可用于绘制训练曲线，分析模型训练过程
    
    参数:
        history: Keras 训练历史对象
    """
    print("\n" + "="*60)
    print("正在保存训练历史...")
    print("="*60)
    
    # 确保历史目录存在
    os.makedirs(config.HISTORY_DIR, exist_ok=True)
    
    # 保存训练历史为 pickle 文件
    # pickle 是 Python 标准的对象序列化格式
    with open(config.HISTORY_PATH, 'wb') as f:
        pickle.dump(history.history, f)
    
    print(f"训练历史已保存: {config.HISTORY_PATH}")
    
    # 绘制训练曲线
    plt.figure(figsize=(14, 5))
    
    # 绘制损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 绘制准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存训练曲线图
    history_plot_path = os.path.join(config.HISTORY_DIR, 'training_history.png')
    plt.savefig(history_plot_path, dpi=300, bbox_inches='tight')
    print(f"训练曲线图已保存: {history_plot_path}")
    plt.close()

def save_test_data(x_test, y_test):
    """
    保存测试数据
    
    将测试数据保存为 npz 格式，供 Streamlit 应用使用
    npz 是 NumPy 的压缩格式，可以存储多个数组
    
    参数:
        x_test: 测试集图像
        y_test: 测试集标签
    """
    print("\n" + "="*60)
    print("正在保存测试数据...")
    print("="*60)
    
    # 确保数据目录存在
    os.makedirs(config.DATA_DIR, exist_ok=True)
    
    # 保存测试数据
    np.savez(
        config.TEST_DATA_PATH,
        x_test=x_test,
        y_test=y_test
    )
    
    print(f"测试数据已保存: {config.TEST_DATA_PATH}")

def main():
    """
    主函数
    
    执行完整的训练流程:
    1. 创建必要的目录
    2. 加载并预处理数据
    3. 构建模型
    4. 创建数据生成器 (如果启用数据增强)
    5. 训练模型
    6. 评估模型
    7. 保存训练历史
    8. 保存测试数据
    """
    print("="*60)
    print("CIFAR-10 CNN 模型训练")
    print("="*60)
    
    # 1. 创建必要的目录
    config.create_directories()
    
    # 2. 加载并预处理数据
    x_train, y_train, x_test, y_test = load_and_preprocess_data()
    
    # 3. 构建模型
    model = build_cnn_model()
    
    # 4. 创建数据生成器
    datagen = create_data_generator()
    
    # 5. 训练模型
    history = train_model(model, x_train, y_train, x_test, y_test, datagen)
    
    # 6. 评估模型
    evaluate_model(model, x_test, y_test)
    
    # 7. 保存训练历史
    save_history(history)
    
    # 8. 保存测试数据
    save_test_data(x_test, y_test)
    
    print("\n" + "="*60)
    print("训练流程完成!")
    print("="*60)
    print(f"模型保存在: {config.MODEL_PATH}")
    print(f"训练历史保存在: {config.HISTORY_PATH}")
    print(f"测试数据保存在: {config.TEST_DATA_PATH}")

if __name__ == "__main__":
    main()
