# -*- coding: utf-8 -*-
"""
安装依赖和验证环境
运行此脚本以确保所有依赖都已正确安装
"""

import sys
import subprocess

def install_dependencies():
    """
    安装 requirements.txt 中列出的所有依赖
    """
    print("="*60)
    print("正在安装依赖...")
    print("="*60)
    
    try:
        # 使用 pip 安装依赖
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'
        ])
        print("\n✅ 依赖安装成功!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 依赖安装失败: {e}")
        return False

def verify_environment():
    """
    验证关键库是否已正确安装
    """
    print("\n" + "="*60)
    print("正在验证环境...")
    print("="*60)
    
    libraries = [
        ('tensorflow', 'TensorFlow'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('streamlit', 'Streamlit'),
        ('PIL', 'Pillow'),
        ('sklearn', 'Scikit-learn'),
        ('pandas', 'Pandas')
    ]
    
    all_available = True
    
    for lib_name, display_name in libraries:
        try:
            __import__(lib_name)
            print(f"✅ {display_name}: 已安装")
        except ImportError:
            print(f"❌ {display_name}: 未安装")
            all_available = False
    
    if all_available:
        print("\n🎉 所有依赖都已正确安装!")
        print("\n接下来的步骤:")
        print("1. 运行 'python train_model.py' 训练模型")
        print("2. 运行 'streamlit run app.py' 启动应用")
    else:
        print("\n⚠️  部分依赖未安装，请运行 'python setup.py install' 安装所有依赖")
    
    return all_available

def main():
    """
    主函数
    """
    print("CIFAR-10 CNN 分类器 - 环境设置")
    print("="*60)
    
    # 询问用户是否要安装依赖
    response = input("\n是否要安装所有依赖? (y/n): ").strip().lower()
    
    if response == 'y':
        install_dependencies()
    
    # 验证环境
    verify_environment()

if __name__ == "__main__":
    main()
