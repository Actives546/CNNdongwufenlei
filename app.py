# -*- coding: utf-8 -*-
"""
CIFAR-10 图像分类器 Streamlit 应用
提供用户友好的界面，用于:
1. 上传图片或选择测试集示例
2. 实时预测图像类别
3. 显示置信度条形图
4. 展示混淆矩阵和训练曲线
"""

import streamlit as st
import numpy as np
import pickle
import os
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免在 Streamlit 中显示问题
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.metrics import confusion_matrix, classification_report

# 导入配置文件
import config

# ==================== 页面配置 ====================
# 设置 Streamlit 页面的基本配置
st.set_page_config(
    page_title=config.APP_TITLE,  # 页面标题
    page_icon="🖼️",  # 页面图标
    layout=config.PAGE_LAYOUT,  # 页面布局 (wide 或 centered)
    initial_sidebar_state=config.SIDEBAR_STATE  # 侧边栏初始状态
)

# ==================== 自定义样式 ====================
# 使用自定义 CSS 美化界面
st.markdown("""
<style>
    /* 主标题样式 */
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    /* 副标题样式 */
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* 预测结果样式 */
    .prediction-result {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f8ff;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    
    /* 置信度标签样式 */
    .confidence-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        background-color: #1f77b4;
        color: white;
        font-weight: bold;
        margin-left: 0.5rem;
    }
    
    /* 信息框样式 */
    .info-box {
        background-color: #e7f3fe;
        border-left: 5px solid #2196F3;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 0.5rem 0.5rem 0;
    }
    
    /* 成功框样式 */
    .success-box {
        background-color: #ddffdd;
        border-left: 5px solid #4CAF50;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 0.5rem 0.5rem 0;
    }
    
    /* 警告框样式 */
    .warning-box {
        background-color: #ffffcc;
        border-left: 5px solid #ffeb3b;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 0.5rem 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== 缓存加载函数 ====================
# 使用 @st.cache_resource 装饰器缓存资源，避免重复加载
# 这对于大型模型和数据特别重要，可以显著提高应用响应速度

@st.cache_resource
def load_trained_model():
    """
    加载训练好的 CNN 模型
    
    使用 st.cache_resource 装饰器缓存模型，
    这样模型只会在应用启动时加载一次，而不是每次用户交互都重新加载
    
    返回:
        keras.Model: 加载的模型，如果加载失败则返回 None
    """
    try:
        # 检查模型文件是否存在
        if not os.path.exists(config.MODEL_PATH):
            st.error(f"❌ 模型文件不存在: {config.MODEL_PATH}")
            st.warning("请先运行 train_model.py 训练模型")
            return None
        
        # 加载模型
        # load_model 会加载模型结构、权重和训练配置
        model = load_model(config.MODEL_PATH)
        st.success("✅ 模型加载成功!")
        return model
    
    except Exception as e:
        st.error(f"❌ 加载模型时出错: {str(e)}")
        return None

@st.cache_resource
def load_test_data():
    """
    加载测试数据
    
    测试数据保存在 npz 格式文件中，包含:
    - x_test: 测试集图像 (10000, 32, 32, 3)
    - y_test: 测试集标签 (10000, 10) one-hot 编码
    
    返回:
        tuple: (x_test, y_test) 如果加载成功，否则 (None, None)
    """
    try:
        # 检查测试数据文件是否存在
        if not os.path.exists(config.TEST_DATA_PATH):
            st.error(f"❌ 测试数据文件不存在: {config.TEST_DATA_PATH}")
            return None, None
        
        # 加载 npz 文件
        # npz 文件是 NumPy 的压缩格式，可以存储多个数组
        data = np.load(config.TEST_DATA_PATH)
        x_test = data['x_test']
        y_test = data['y_test']
        
        st.success("✅ 测试数据加载成功!")
        return x_test, y_test
    
    except Exception as e:
        st.error(f"❌ 加载测试数据时出错: {str(e)}")
        return None, None

@st.cache_resource
def load_training_history():
    """
    加载训练历史
    
    训练历史保存在 pickle 格式文件中，包含:
    - loss: 每个 epoch 的训练损失
    - accuracy: 每个 epoch 的训练准确率
    - val_loss: 每个 epoch 的验证损失
    - val_accuracy: 每个 epoch 的验证准确率
    
    返回:
        dict: 训练历史字典，如果加载失败则返回 None
    """
    try:
        # 检查训练历史文件是否存在
        if not os.path.exists(config.HISTORY_PATH):
            st.error(f"❌ 训练历史文件不存在: {config.HISTORY_PATH}")
            return None
        
        # 加载 pickle 文件
        # pickle 是 Python 标准的对象序列化格式
        with open(config.HISTORY_PATH, 'rb') as f:
            history = pickle.load(f)
        
        st.success("✅ 训练历史加载成功!")
        return history
    
    except Exception as e:
        st.error(f"❌ 加载训练历史时出错: {str(e)}")
        return None

# ==================== 图像预处理函数 ====================
def preprocess_image(image, target_size=(32, 32)):
    """
    预处理图像，使其符合模型输入要求
    
    处理步骤:
    1. 调整图像大小到目标尺寸 (32x32)
    2. 转换为 RGB 模式 (确保是 3 通道)
    3. 转换为 NumPy 数组
    4. 归一化像素值到 [0, 1] 范围
    5. 添加批次维度 (从 (32, 32, 3) 变为 (1, 32, 32, 3))
    
    参数:
        image: PIL Image 对象或类似图像
        target_size: 目标尺寸，默认为 (32, 32)
    
    返回:
        numpy.ndarray: 预处理后的图像数组，形状为 (1, 32, 32, 3)
    """
    try:
        # 确保是 PIL Image 对象
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        
        # 调整图像大小
        # 使用 LANCZOS 重采样方法，这是高质量缩小的最佳选择
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        
        # 转换为 RGB 模式
        # 确保图像有 3 个颜色通道 (RGB)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 转换为 NumPy 数组
        # img_to_array 将 PIL 图像转换为形状为 (height, width, channels) 的数组
        image_array = img_to_array(image)
        
        # 归一化像素值
        # 将像素值从 [0, 255] 缩放到 [0, 1]
        image_array = image_array.astype('float32') / config.PIXEL_NORMALIZATION
        
        # 添加批次维度
        # 模型期望的输入形状是 (batch_size, height, width, channels)
        # 这里我们添加一个批次维度，batch_size=1
        image_array = np.expand_dims(image_array, axis=0)
        
        return image_array
    
    except Exception as e:
        st.error(f"❌ 图像预处理时出错: {str(e)}")
        return None

# ==================== 预测函数 ====================
def predict_image(model, image_array):
    """
    使用模型预测图像类别
    
    参数:
        model: 训练好的 Keras 模型
        image_array: 预处理后的图像数组，形状为 (1, 32, 32, 3)
    
    返回:
        tuple: (predicted_class, confidence, predictions)
            - predicted_class: 预测的类别索引
            - confidence: 预测类别的置信度 (概率)
            - predictions: 所有类别的概率分布数组
    """
    try:
        # 进行预测
        # model.predict 返回形状为 (1, 10) 的数组
        # 每个元素表示对应类别的概率
        predictions = model.predict(image_array, verbose=0)
        
        # 获取预测的类别索引
        # argmax 返回概率最大的索引
        predicted_class = np.argmax(predictions[0])
        
        # 获取预测类别的置信度
        confidence = predictions[0][predicted_class]
        
        return predicted_class, confidence, predictions[0]
    
    except Exception as e:
        st.error(f"❌ 预测时出错: {str(e)}")
        return None, None, None

# ==================== 可视化函数 ====================
def plot_confidence_bar(predictions, class_names):
    """
    绘制置信度条形图
    
    使用 Matplotlib 绘制水平条形图，显示每个类别的预测置信度
    
    参数:
        predictions: 所有类别的概率分布数组，形状为 (10,)
        class_names: 类别名称列表
    
    返回:
        matplotlib.figure.Figure: 绘制好的图表对象
    """
    # 创建图形
    # figsize 设置图表大小，dpi 设置分辨率
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 获取类别索引和置信度
    indices = np.arange(len(class_names))
    confidences = predictions * 100  # 转换为百分比
    
    # 绘制水平条形图
    # 使用蓝色系颜色映射，置信度越高颜色越深
    bars = ax.barh(indices, confidences, color=plt.cm.Blues(confidences / 100))
    
    # 设置 y 轴标签
    ax.set_yticks(indices)
    ax.set_yticklabels(class_names, fontsize=11)
    
    # 设置 x 轴
    ax.set_xlabel('Confidence (%)', fontsize=12)
    ax.set_xlim(0, 100)  # x 轴范围从 0 到 100%
    
    # 添加标题
    ax.set_title('Prediction Confidence', fontsize=14, fontweight='bold')
    
    # 在条形图上添加数值标签
    for bar, conf in zip(bars, confidences):
        width = bar.get_width()
        # 只有当置信度大于 1% 时才显示标签，避免拥挤
        if width > 1:
            ax.text(
                width + 1,  # 文本位置 (x 坐标)
                bar.get_y() + bar.get_height() / 2,  # 文本位置 (y 坐标)
                f'{conf:.1f}%',  # 显示的文本
                va='center',  # 垂直居中
                fontsize=10,
                fontweight='medium'
            )
    
    # 反转 y 轴，使置信度最高的类别显示在顶部
    ax.invert_yaxis()
    
    # 调整布局，防止标签被裁剪
    plt.tight_layout()
    
    return fig

def plot_training_history(history):
    """
    绘制训练历史曲线
    
    绘制两个子图:
    1. 训练损失和验证损失随 epoch 的变化
    2. 训练准确率和验证准确率随 epoch 的变化
    
    参数:
        history: 训练历史字典，包含 'loss', 'accuracy', 'val_loss', 'val_accuracy'
    
    返回:
        matplotlib.figure.Figure: 绘制好的图表对象
    """
    # 创建包含两个子图的图形
    # 1 行 2 列的布局
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # ==================== 绘制损失曲线 ====================
    # 训练损失
    ax1.plot(history['loss'], 'b-', label='Training Loss', linewidth=2)
    # 验证损失 (如果存在)
    if 'val_loss' in history:
        ax1.plot(history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    
    # 设置损失图的属性
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)  # 添加网格线，透明度 0.3
    
    # ==================== 绘制准确率曲线 ====================
    # 训练准确率
    ax2.plot(history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    # 验证准确率 (如果存在)
    if 'val_accuracy' in history:
        ax2.plot(history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    
    # 设置准确率图的属性
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 调整布局
    plt.tight_layout()
    
    return fig

def compute_and_plot_confusion_matrix(model, x_test, y_test, class_names):
    """
    实时计算并绘制混淆矩阵
    
    重要改进:
    - 不再加载训练阶段生成的静态图片
    - 在应用内实时计算混淆矩阵，确保使用的是当前加载的模型
    - 这样可以反映模型的真实性能，而不是依赖历史图片
    
    步骤:
    1. 使用模型对测试集进行预测
    2. 将概率分布转换为类别标签
    3. 计算混淆矩阵
    4. 使用 seaborn 绘制热力图
    5. 计算并显示关键指标 (准确率、精确率、召回率、F1值)
    
    参数:
        model: 训练好的 Keras 模型
        x_test: 测试集图像，形状为 (n_samples, 32, 32, 3)
        y_test: 测试集标签 (one-hot 编码)，形状为 (n_samples, 10)
        class_names: 类别名称列表
    
    返回:
        tuple: (fig, metrics)
            - fig: matplotlib.figure.Figure 对象，绘制好的混淆矩阵图
            - metrics: 字典，包含关键评估指标
    """
    print("正在实时计算混淆矩阵...")
    
    # ==================== 步骤 1: 进行预测 ====================
    # 使用模型对测试集进行预测
    # verbose=0 表示不显示进度条
    # y_pred 是概率分布，形状为 (n_samples, 10)
    y_pred = model.predict(x_test, verbose=0)
    
    # ==================== 步骤 2: 转换为类别标签 ====================
    # 将概率分布转换为类别索引
    # argmax 返回每行最大值的索引
    # y_pred_classes 形状为 (n_samples,)，值为 0-9 的整数
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # 将真实标签从 one-hot 编码转换为类别索引
    # y_true_classes 形状为 (n_samples,)，值为 0-9 的整数
    y_true_classes = np.argmax(y_test, axis=1)
    
    # ==================== 步骤 3: 计算混淆矩阵 ====================
    # 混淆矩阵是一个 10x10 的矩阵
    # cm[i][j] 表示真实类别为 i，被预测为 j 的样本数量
    # 对角线元素 cm[i][i] 表示正确预测的数量
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    
    # ==================== 步骤 4: 计算关键指标 ====================
    # 计算总体准确率
    # 准确率 = 正确预测的样本数 / 总样本数
    total_samples = len(y_true_classes)
    correct_predictions = np.sum(y_pred_classes == y_true_classes)
    accuracy = correct_predictions / total_samples
    
    # 计算每个类别的精确率、召回率、F1 值
    # 使用 classification_report 生成详细报告
    # output_dict=True 表示返回字典格式
    report = classification_report(
        y_true_classes, 
        y_pred_classes, 
        target_names=class_names,
        output_dict=True
    )
    
    # 提取宏观平均指标 (所有类别的平均值)
    macro_avg = report.get('macro avg', {
        'precision': 0,
        'recall': 0,
        'f1-score': 0
    })
    
    # 整理指标字典
    metrics = {
        'accuracy': accuracy,
        'precision': macro_avg['precision'],
        'recall': macro_avg['recall'],
        'f1_score': macro_avg['f1-score'],
        'total_samples': total_samples,
        'correct_predictions': correct_predictions,
        'confusion_matrix': cm
    }
    
    # ==================== 步骤 5: 绘制混淆矩阵 ====================
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 使用 seaborn 绘制热力图
    # annot=True 表示在每个单元格显示数值
    # fmt='d' 表示显示整数
    # cmap='Blues' 表示使用蓝色系颜色映射
    # linewidths=0.5 表示单元格之间添加细边框
    # annot_kws 设置注释文字的大小
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
        annot_kws={'size': 10}
    )
    
    # 设置标题和标签
    ax.set_title(
        'Confusion Matrix (Real-time Computation)',
        fontsize=16,
        fontweight='bold',
        pad=20
    )
    ax.set_xlabel('Predicted Class', fontsize=12, labelpad=10)
    ax.set_ylabel('True Class', fontsize=12, labelpad=10)
    
    # 旋转 x 轴标签，防止重叠
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    # 调整布局
    plt.tight_layout()
    
    return fig, metrics

# ==================== 主应用函数 ====================
def main():
    """
    主应用函数
    
    构建 Streamlit 应用的用户界面，包括:
    1. 页面标题和介绍
    2. 侧边栏导航
    3. 图像预测页面 (上传图片或选择测试集示例)
    4. 模型分析页面 (训练曲线)
    5. 关于页面
    """
    # ==================== 页面标题 ====================
    # 使用 HTML 格式显示主标题和副标题
    st.markdown(f'<h1 class="main-header">{config.APP_TITLE}</h1>', unsafe_allow_html=True)
    st.markdown(f'<p class="sub-header">{config.APP_SUBTITLE}</p>', unsafe_allow_html=True)
    
    # ==================== 加载资源 ====================
    # 在侧边栏显示加载状态
    with st.sidebar:
        st.header("📦 资源加载")
        
        # 加载模型
        with st.spinner("正在加载模型..."):
            model = load_trained_model()
        
        # 加载测试数据
        with st.spinner("正在加载测试数据..."):
            x_test, y_test = load_test_data()
        
        # 加载训练历史
        with st.spinner("正在加载训练历史..."):
            history = load_training_history()
        
        # 显示加载状态
        st.divider()
        st.subheader("📊 系统状态")
        if model:
            st.success("✅ 模型已加载")
        else:
            st.error("❌ 模型未加载")
        
        if x_test is not None:
            st.success("✅ 测试数据已加载")
        else:
            st.error("❌ 测试数据未加载")
        
        if history:
            st.success("✅ 训练历史已加载")
        else:
            st.error("❌ 训练历史未加载")
    
    # ==================== 导航菜单 ====================
    # 在侧边栏创建导航菜单
    st.sidebar.divider()
    st.sidebar.header("🧭 导航")
    page = st.sidebar.radio(
        "选择页面",
        ["🖼️ 图像预测", "📈 模型分析", "ℹ️ 关于"],
        label_visibility="collapsed"
    )
    
    # ==================== 页面 1: 图像预测 ====================
    if page == "🖼️ 图像预测":
        st.header("🔍 图像预测")
        
        # 检查模型是否已加载
        if model is None:
            st.warning("⚠️ 模型未加载，无法进行预测。请先训练模型。")
            st.info("💡 运行 `python train_model.py` 来训练模型")
            return
        
        # 预测选项
        st.subheader("📋 选择预测方式")
        
        # 使用选项卡组织不同的预测方式
        tab1, tab2 = st.tabs(["📤 上传图片", "🎯 选择测试集示例"])
        
        # -------------------- 选项卡 1: 上传图片 --------------------
        with tab1:
            st.markdown("### 上传自己的图片")
            st.markdown("支持 JPG、PNG、JPEG 格式，图片将自动调整为 32x32 像素")
            
            # 文件上传组件
            # type 参数限制可上传的文件类型
            uploaded_file = st.file_uploader(
                "选择一张图片",
                type=['jpg', 'jpeg', 'png'],
                key="uploaded_file"
            )
            
            # 如果用户上传了文件
            if uploaded_file is not None:
                try:
                    # 打开上传的图片
                    image = Image.open(uploaded_file)
                    
                    # 显示原图
                    st.subheader("📷 上传的图片")
                    
                    # 创建两列布局
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        # 显示原始图片
                        st.image(
                            image,
                            caption="原始图片",
                            use_container_width=True
                        )
                        st.caption(f"原始尺寸: {image.size}")
                    
                    # 预处理图像
                    processed_image = preprocess_image(image)
                    
                    if processed_image is not None:
                        # 显示预处理后的图像
                        with col2:
                            # 从数组恢复图像用于显示
                            # 需要移除批次维度，并转换回 0-255 范围
                            display_image = (processed_image[0] * 255).astype('uint8')
                            st.image(
                                display_image,
                                caption="预处理后的图片 (32x32)",
                                use_container_width=True
                            )
                            st.caption("已调整大小并归一化")
                        
                        # 进行预测
                        with st.spinner("正在预测..."):
                            predicted_class, confidence, predictions = predict_image(model, processed_image)
                        
                        if predicted_class is not None:
                            # 显示预测结果
                            st.divider()
                            st.subheader("🎯 预测结果")
                            
                            # 获取预测的类别名称
                            predicted_class_name = config.CIFAR10_CLASSES[predicted_class]
                            
                            # 显示预测结果卡片
                            st.markdown(
                                f"""
                                <div class="prediction-result">
                                    <h3 style="margin: 0 0 0.5rem 0;">
                                        预测类别: <span style="color: #1f77b4;">{predicted_class_name}</span>
                                    </h3>
                                    <p style="margin: 0; font-size: 1.1rem;">
                                        置信度: <span class="confidence-badge">{confidence*100:.1f}%</span>
                                    </p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            
                            # 绘制置信度条形图
                            st.subheader("📊 置信度分布")
                            fig = plot_confidence_bar(predictions, config.CIFAR10_CLASSES)
                            st.pyplot(fig)
                            plt.close(fig)  # 关闭图形，释放内存
                
                except Exception as e:
                    st.error(f"❌ 处理图片时出错: {str(e)}")
        
        # -------------------- 选项卡 2: 选择测试集示例 --------------------
        with tab2:
            st.markdown("### 从测试集中选择示例")
            st.markdown("CIFAR-10 测试集包含 10,000 张标注图片，涵盖 10 个类别")
            
            # 检查测试数据是否已加载
            if x_test is None:
                st.warning("⚠️ 测试数据未加载，无法选择测试集示例。")
                return
            
            # 类别选择
            st.subheader("📋 选择类别和示例")
            
            # 创建两列布局
            col1, col2 = st.columns([1, 1])
            
            with col1:
                # 类别选择下拉框
                selected_class_name = st.selectbox(
                    "选择类别",
                    config.CIFAR10_CLASSES,
                    key="class_selector"
                )
            
            # 获取选定类别的索引
            selected_class_idx = config.CIFAR10_CLASSES.index(selected_class_name)
            
            # 找出该类别的所有测试样本
            # y_test 是 one-hot 编码，argmax 后得到类别索引
            y_test_classes = np.argmax(y_test, axis=1)
            class_indices = np.where(y_test_classes == selected_class_idx)[0]
            
            with col2:
                # 示例选择滑块
                # 让用户选择该类别中的第几个示例
                example_index = st.slider(
                    "选择示例序号",
                    min_value=0,
                    max_value=min(len(class_indices) - 1, 99),  # 最多显示 100 个示例
                    value=0,
                    key="example_selector"
                )
            
            # 获取选定的测试样本
            # class_indices 存储了该类别所有样本在测试集中的索引
            test_idx = class_indices[example_index]
            test_image = x_test[test_idx]
            test_label = y_test[test_idx]
            
            # 显示测试图片
            st.divider()
            st.subheader("📷 测试图片")
            
            # 创建两列布局
            col1, col2 = st.columns([1, 1])
            
            with col1:
                # 显示测试图片
                # 需要将归一化的数组转换回 0-255 范围的整数
                display_test_image = (test_image * 255).astype('uint8')
                st.image(
                    display_test_image,
                    caption=f"测试集示例 (类别: {selected_class_name})",
                    use_container_width=True
                )
            
            with col2:
                st.markdown("### 📋 图片信息")
                st.write(f"**类别索引:** {selected_class_idx}")
                st.write(f"**类别名称:** {selected_class_name}")
                st.write(f"**测试集索引:** {test_idx}")
                st.write(f"**图片尺寸:** {test_image.shape}")
                
                # 信息框
                st.markdown(
                    f"""
                    <div class="info-box">
                        <strong>💡 提示:</strong><br>
                        这是 CIFAR-10 测试集中的真实样本，标签为 <strong>{selected_class_name}</strong>。
                        模型将尝试预测它的类别。
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            # 预测按钮
            if st.button("🔍 开始预测", type="primary", use_container_width=True):
                # 预处理图像
                # 测试图像已经是 (32, 32, 3) 形状，但需要添加批次维度
                processed_test_image = np.expand_dims(test_image, axis=0)
                
                # 进行预测
                with st.spinner("正在预测..."):
                    predicted_class, confidence, predictions = predict_image(model, processed_test_image)
                
                if predicted_class is not None:
                    # 显示预测结果
                    st.divider()
                    st.subheader("🎯 预测结果")
                    
                    # 获取预测的类别名称
                    predicted_class_name = config.CIFAR10_CLASSES[predicted_class]
                    true_class_name = selected_class_name
                    
                    # 判断预测是否正确
                    is_correct = predicted_class_name == true_class_name
                    
                    # 显示预测结果
                    if is_correct:
                        st.markdown(
                            f"""
                            <div class="success-box">
                                <h3 style="margin: 0 0 0.5rem 0; color: #4CAF50;">
                                    ✅ 预测正确!
                                </h3>
                                <p style="margin: 0; font-size: 1.1rem;">
                                    预测类别: <strong>{predicted_class_name}</strong>
                                    <span class="confidence-badge">{confidence*100:.1f}%</span>
                                </p>
                                <p style="margin: 0.5rem 0 0 0;">
                                    真实类别: <strong>{true_class_name}</strong>
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="warning-box">
                                <h3 style="margin: 0 0 0.5rem 0; color: #ff9800;">
                                    ⚠️ 预测错误
                                </h3>
                                <p style="margin: 0; font-size: 1.1rem;">
                                    预测类别: <strong>{predicted_class_name}</strong>
                                    <span class="confidence-badge">{confidence*100:.1f}%</span>
                                </p>
                                <p style="margin: 0.5rem 0 0 0;">
                                    真实类别: <strong>{true_class_name}</strong>
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    
                    # 绘制置信度条形图
                    st.subheader("📊 置信度分布")
                    fig = plot_confidence_bar(predictions, config.CIFAR10_CLASSES)
                    st.pyplot(fig)
                    plt.close(fig)
    
    # ==================== 页面 2: 模型分析 ====================
    elif page == "📈 模型分析":
        st.header("📊 模型分析")
        
        # 检查训练历史是否已加载
        if history is None:
            st.warning("⚠️ 训练历史未加载，无法显示模型分析。")
            return
        
        # 训练曲线
        st.subheader("📉 训练曲线")
        st.markdown("""
        训练曲线显示了模型在训练过程中的性能变化:
        - **训练损失**: 模型在训练集上的误差
        - **验证损失**: 模型在验证集上的误差 (用于监控过拟合)
        - **训练准确率**: 模型在训练集上的正确率
        - **验证准确率**: 模型在验证集上的正确率
        """)
        
        # 绘制训练曲线
        fig = plot_training_history(history)
        st.pyplot(fig)
        plt.close(fig)
        
        # 训练统计信息
        st.divider()
        st.subheader("📋 训练统计")
        
        # 创建三列布局
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "训练轮数",
                f"{len(history['loss'])}",
                help="模型训练的总轮数"
            )
        
        with col2:
            final_accuracy = history['accuracy'][-1] * 100
            st.metric(
                "最终训练准确率",
                f"{final_accuracy:.1f}%",
                help="最后一个 epoch 的训练准确率"
            )
        
        with col3:
            if 'val_accuracy' in history:
                final_val_accuracy = history['val_accuracy'][-1] * 100
                st.metric(
                    "最终验证准确率",
                    f"{final_val_accuracy:.1f}%",
                    help="最后一个 epoch 的验证准确率"
                )
            else:
                st.metric(
                    "最终验证准确率",
                    "N/A",
                    help="未记录验证准确率"
                )
        
        # ==================== 混淆矩阵 (实时计算) ====================
        st.divider()
        st.subheader("🔲 混淆矩阵 (实时计算)")
        st.markdown("""
        混淆矩阵显示了模型在测试集上的详细预测结果:
        - **行**: 真实类别
        - **列**: 预测类别
        - **对角线**: 正确预测的数量
        - **非对角线**: 错误预测的数量
        
        **重要改进**: 混淆矩阵现在是实时计算的，而不是加载训练阶段生成的静态图片。
        这样可以确保使用的是当前加载的模型，反映模型的真实性能。
        """)
        
        # 检查模型和测试数据是否已加载
        if model is None or x_test is None:
            st.warning("⚠️  模型或测试数据未加载，无法计算混淆矩阵。")
            st.info("💡 请确保已运行 `python train_model.py` 训练模型并保存数据。")
        else:
            # 添加计算按钮
            # 因为计算混淆矩阵需要对 10000 张图片进行预测，可能需要一些时间
            # 所以添加一个按钮让用户手动触发
            if st.button("🔄 计算混淆矩阵", type="primary", use_container_width=True):
                with st.spinner("正在实时计算混淆矩阵 (对 10,000 张测试图片进行预测)..."):
                    try:
                        # 实时计算混淆矩阵
                        cm_fig, metrics = compute_and_plot_confusion_matrix(
                            model, 
                            x_test, 
                            y_test, 
                            config.CIFAR10_CLASSES
                        )
                        
                        # ==================== 显示关键指标 ====================
                        st.divider()
                        st.subheader("� 模型性能指标")
                        
                        # 创建 4 列布局显示关键指标
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric(
                                "总体准确率",
                                f"{metrics['accuracy']*100:.2f}%",
                                help="正确预测的样本数 / 总样本数"
                            )
                        
                        with col2:
                            st.metric(
                                "精确率 (Macro Avg)",
                                f"{metrics['precision']*100:.2f}%",
                                help="所有类别的精确率平均值"
                            )
                        
                        with col3:
                            st.metric(
                                "召回率 (Macro Avg)",
                                f"{metrics['recall']*100:.2f}%",
                                help="所有类别的召回率平均值"
                            )
                        
                        with col4:
                            st.metric(
                                "F1 值 (Macro Avg)",
                                f"{metrics['f1_score']*100:.2f}%",
                                help="精确率和召回率的调和平均值"
                            )
                        
                        # 显示详细统计
                        st.caption(
                            f"总样本数: {metrics['total_samples']:,} | "
                            f"正确预测: {metrics['correct_predictions']:,} | "
                            f"错误预测: {metrics['total_samples'] - metrics['correct_predictions']:,}"
                        )
                        
                        # ==================== 显示混淆矩阵图 ====================
                        st.divider()
                        st.subheader("📈 混淆矩阵热力图")
                        
                        # 显示混淆矩阵图
                        st.pyplot(cm_fig)
                        plt.close(cm_fig)  # 关闭图形，释放内存
                        
                        # 显示信息提示
                        st.success("✅ 混淆矩阵计算完成!")
                        st.info(
                            "💡 **解读混淆矩阵**: "
                            "对角线颜色越深表示该类别预测越准确。"
                            "非对角线的深色区域表示模型容易混淆的类别对。"
                        )
                        
                    except Exception as e:
                        st.error(f"❌ 计算混淆矩阵时出错: {str(e)}")
                        st.exception(e)
            else:
                # 按钮未点击时显示提示
                st.info("👆 点击上方按钮实时计算混淆矩阵")
    
    # ==================== 页面 3: 关于 ====================
    elif page == "ℹ️ 关于":
        st.header("ℹ️ 关于此项目")
        
        # 项目介绍
        st.subheader("📋 项目简介")
        st.markdown("""
        这是一个基于 **卷积神经网络 (CNN)** 的图像分类系统，使用 **CIFAR-10** 数据集进行训练。
        
        ### 什么是 CIFAR-10?
        CIFAR-10 是一个常用的图像分类数据集，包含:
        - **60,000 张** 32x32 像素的彩色图像
        - **10 个类别**，每个类别 6,000 张图像
        - **50,000 张** 训练图像，**10,000 张** 测试图像
        
        ### 10 个类别包括:
        """)
        
        # 显示类别列表
        col1, col2 = st.columns(2)
        with col1:
            for i, cls in enumerate(config.CIFAR10_CLASSES[:5]):
                st.write(f"{i+1}. **{cls}**")
        with col2:
            for i, cls in enumerate(config.CIFAR10_CLASSES[5:], 5):
                st.write(f"{i+1}. **{cls}**")
        
        # 模型架构
        st.divider()
        st.subheader("🏗️ 模型架构")
        st.markdown("""
        本项目使用的卷积神经网络架构:
        
        ```
        输入层 (32x32x3)
            ↓
        卷积块 1: Conv2D(32) → ReLU → BatchNorm → Conv2D(32) → ReLU → BatchNorm → MaxPool → Dropout(0.25)
            ↓
        卷积块 2: Conv2D(64) → ReLU → BatchNorm → Conv2D(64) → ReLU → BatchNorm → MaxPool → Dropout(0.3)
            ↓
        卷积块 3: Conv2D(128) → ReLU → BatchNorm → Conv2D(128) → ReLU → BatchNorm → MaxPool → Dropout(0.4)
            ↓
        全连接层: Flatten → Dense(512) → ReLU → BatchNorm → Dropout(0.5)
            ↓
        输出层: Dense(10) → Softmax
        ```
        
        ### 关键技术:
        - **卷积层**: 提取图像特征
        - **批归一化**: 加速训练，防止梯度消失
        - **Dropout**: 防止过拟合
        - **数据增强**: 扩充训练数据
        - **早停**: 防止过拟合
        """)
        
        # 使用说明
        st.divider()
        st.subheader("📖 使用说明")
        st.markdown("""
        ### 1. 训练模型
        运行以下命令训练模型:
        ```bash
        python train_model.py
        ```
        
        这将:
        - 下载 CIFAR-10 数据集
        - 构建并训练 CNN 模型
        - 保存训练好的模型
        - 保存训练历史
        - 保存测试数据
        
        ### 2. 启动 Streamlit 应用
        运行以下命令启动 Web 应用:
        ```bash
        streamlit run app.py
        ```
        
        ### 3. 使用应用
        - **图像预测页面**: 上传图片或选择测试集示例进行预测
        - **模型分析页面**: 查看训练曲线和混淆矩阵
        - **关于页面**: 了解项目详情
        """)
        
        # 技术栈
        st.divider()
        st.subheader("🛠️ 技术栈")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("深度学习框架", "TensorFlow/Keras")
        
        with col2:
            st.metric("Web 框架", "Streamlit")
        
        with col3:
            st.metric("数据处理", "NumPy/Pandas")
        
        with col4:
            st.metric("可视化", "Matplotlib/Seaborn")

# ==================== 运行应用 ====================
if __name__ == "__main__":
    main()
