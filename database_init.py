import mysql.connector
from mysql.connector import Error
import os

def create_database_and_table():
    """创建数据库和用户表"""
    try:
        # 连接到MySQL服务器
        connection = mysql.connector.connect(
            host='localhost',
            port=3306,
            user='root',
            password='root'
        )
        
        if connection.is_connected():
            cursor = connection.cursor()
            
            # 创建数据库
            cursor.execute("CREATE DATABASE IF NOT EXISTS face_recognition")
            print("数据库 'face_recognition' 创建成功或已存在")
            
            # 使用数据库
            cursor.execute("USE face_recognition")
            
            # 创建用户表
            create_table_query = """
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(100) UNIQUE NOT NULL,
                face_encoding LONGTEXT NOT NULL,
                face_image_path VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
            cursor.execute(create_table_query)
            print("用户表创建成功或已存在")
            
            connection.commit()
            
    except Error as e:
        print(f"数据库操作错误: {e}")
    finally:
        if connection.is_connected():
            cursor.close()
            connection.close()
            print("MySQL连接已关闭")

def get_database_connection():
    """获取数据库连接"""
    try:
        connection = mysql.connector.connect(
            host='localhost',
            port=3306,
            user='root',
            password='root',
            database='face_recognition'
        )
        return connection
    except Error as e:
        print(f"数据库连接错误: {e}")
        return None

if __name__ == "__main__":
    create_database_and_table()