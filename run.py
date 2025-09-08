"""
启动脚本
使用指定的Python环境运行应用
"""
import subprocess # 用于执行外部命令
import sys
import os

def main():
    # 指定的Python环境路径
    python_path = "D:/conda/miniconda3/envs/work3/python.exe"
    # 路径基于当前脚本目录，避免工作目录差异导致找不到文件
    script_dir = os.path.dirname(os.path.abspath(__file__))
    db_init_path = os.path.join(script_dir, "database_init.py")
    app_path = os.path.join(script_dir, "main_app.py")
    
    # 检查Python环境是否存在
    if not os.path.exists(python_path):
        print(f"错误: Python环境不存在: {python_path}")
        print("请检查路径是否正确")
        return
    
    # 首先初始化数据库
    print("正在初始化数据库...")
    try:
        subprocess.run([python_path, db_init_path], check=True)
        print("数据库初始化完成")
    except subprocess.CalledProcessError as e:
        print(f"数据库初始化失败: {e}")
        return
    
    # 启动Streamlit应用
    print("正在启动人脸识别系统...")
    try:
        subprocess.run([python_path, "-m", "streamlit", "run", app_path], check=True)
    except subprocess.CalledProcessError as e:
        print(f"应用启动失败: {e}")
    except KeyboardInterrupt:
        print("\n应用已停止")

if __name__ == "__main__":
    main()