import streamlit as st
import cv2
import numpy as np
import json
import time
from database_init import create_database_and_table, get_database_connection
from face_utils import FaceRecognitionUtils
import mysql.connector
from mysql.connector import Error
import os

# 初始化
if 'face_utils' not in st.session_state:
    st.session_state.face_utils = FaceRecognitionUtils()
    
if 'camera_active' not in st.session_state:
    st.session_state.camera_active = False

def init_database():
    """初始化数据库"""
    create_database_and_table()

def save_user_to_database(username, face_features, image_path):
    """保存用户信息到数据库"""
    try:
        connection = get_database_connection()
        if connection is None:
            return False, "数据库连接失败"
            
        cursor = connection.cursor()
        
        # 将特征转换为JSON字符串
        features_json = json.dumps(face_features)
        
        insert_query = """
        INSERT INTO users (username, face_encoding, face_image_path)
        VALUES (%s, %s, %s)
        """
        
        cursor.execute(insert_query, (username, features_json, image_path))
        connection.commit()
        
        return True, "用户注册成功"
        
    except Error as e:
        if "Duplicate entry" in str(e):
            return False, "用户名已存在"
        return False, f"数据库错误: {e}"
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

def get_all_users():
    """获取所有用户信息，返回 (user_id, username, features)"""
    try:
        connection = get_database_connection()
        if connection is None:
            return []
        cursor = connection.cursor()
        cursor.execute("SELECT id, username, face_encoding FROM users")
        users = cursor.fetchall()
        result = []
        for user_id, username, face_encoding in users:
            features = json.loads(face_encoding)
            result.append((user_id, username, features))
        return result
    except Error as e:
        st.error(f"获取用户信息失败: {e}")
        return []
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

def get_all_user_images():
    """获取所有用户的人脸图像路径，返回 (user_id, username, path) 列表"""
    try:
        connection = get_database_connection()
        if connection is None:
            return []
        cursor = connection.cursor()
        cursor.execute("SELECT id, username, face_image_path FROM users")
        rows = cursor.fetchall()
        return [(user_id, username, path) for user_id, username, path in rows]
    except Error as e:
        st.error(f"获取用户图像失败: {e}")
        return []
    finally:
        if connection and connection.is_connected():
            cursor.close()
            connection.close()

def register_user():
    """用户注册界面"""
    st.header("用户注册")
    
    username = st.text_input("请输入用户名:")
    
    if username and st.button("开始人脸采集"):
        st.write("请按照提示进行人脸采集...")
        
        # 创建摄像头捕获
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("无法打开摄像头")
            return
            
        # 创建显示区域
        frame_placeholder = st.empty()
        status_placeholder = st.empty()
        
        # 采集状态
        collection_states = ["准备", "请向左转头", "请向右转头", "请保持正脸", "采集完成"]
        current_state = 0
        prev_center = None
        collected_images = []
        state_timer = 0
        left_hold_start = None
        right_hold_start = None
        front_hold_start = None
        left_last_seen_time = None
        right_last_seen_time = None
        front_last_seen_time = None
        
        # 开始采集循环
        start_time = time.time()
        
        while current_state < len(collection_states) - 1:
            ret, frame = cap.read()
            if not ret:
                st.error("摄像头读取失败")
                break
                
            # 翻转图像（镜像效果）
            frame = cv2.flip(frame, 1)
            
            # 检测人脸和头部移动
            current_center, direction, message = st.session_state.face_utils.detect_head_movement(frame, prev_center)
            
            # 更新中心点（即使检测不到人脸也保持上一个位置）
            if current_center is not None:
                prev_center = current_center
            
            # 在图像上绘制人脸框
            faces, _ = st.session_state.face_utils.detect_faces_enhanced(frame)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # 状态机逻辑 - 更宽容的转换条件
            if current_state == 0:  # 准备阶段
                status_text = "请保持正脸朝向摄像头，准备开始采集"
                if direction == "center":
                    state_timer += 1
                    if state_timer > 30:  # 1秒后进入下一状态
                        current_state = 1
                        state_timer = 0
                        
            elif current_state == 1:  # 向左转头
                status_text = "请向左转头"
                cond = (direction == "left") or (direction == "unknown" and message == "继续转头动作...")
                now = time.time()
                if cond:
                    left_last_seen_time = now
                    if left_hold_start is None:
                        left_hold_start = now
                    elif now - left_hold_start > 0.8:
                        current_state = 2
                        left_hold_start = None
                        left_last_seen_time = None
                        state_timer = 0
                else:
                    # 抗抖动：允许短暂丢失（0.3s）不清零
                    if left_last_seen_time is None or (now - left_last_seen_time > 0.3):
                        left_hold_start = None
                        
            elif current_state == 2:  # 向右转头
                status_text = "请向右转头"
                cond = (direction == "right") or (direction == "unknown" and message == "继续转头动作...")
                now = time.time()
                if cond:
                    right_last_seen_time = now
                    if right_hold_start is None:
                        right_hold_start = now
                    elif now - right_hold_start > 0.8:
                        current_state = 3
                        right_hold_start = None
                        right_last_seen_time = None
                        state_timer = 0
                else:
                    if right_last_seen_time is None or (now - right_last_seen_time > 0.3):
                        right_hold_start = None
                        
            elif current_state == 3:  # 采集正脸
                status_text = "请保持正脸朝向摄像头，正在采集..."
                is_front, front_message = st.session_state.face_utils.is_front_face(frame)
                now = time.time()
                if is_front:
                    front_last_seen_time = now
                    if front_hold_start is None:
                        front_hold_start = now
                    elif now - front_hold_start > 0.8:
                        collected_images.append(frame.copy())
                        current_state = 4
                else:
                    if front_last_seen_time is None or (now - front_last_seen_time > 0.3):
                        front_hold_start = None
                    status_text = front_message
            
            # 如果有消息，显示消息内容
            if message and current_state < 3:
                status_text += f" - {message}"
                
            # 显示当前帧
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
            status_placeholder.write(f"状态: {status_text}")
            
            # 超时检查
            if time.time() - start_time > 30:  # 30秒超时
                st.error("采集超时，请重试")
                break
                
        cap.release()
        
        # 处理采集到的图像
        if collected_images:
            # 提取人脸特征
            face_data = st.session_state.face_utils.extract_face_features(collected_images[0])
            
            if face_data is not None:
                # 保存人脸图像
                image_path = st.session_state.face_utils.save_face_image(
                    collected_images[0], username
                )
                
                # 保存到数据库
                success, message = save_user_to_database(
                    username, face_data['features'], image_path
                )
                
                if success:
                    st.success(message)
                else:
                    st.error(message)
            else:
                st.error("人脸特征提取失败，请重试")
        else:
            st.error("未能采集到有效的人脸图像")

def verify_user():
    """用户验证界面"""
    st.header("人脸验证")
    
    if st.button("开始人脸验证"):
        st.write("请按照提示进行人脸验证...")
        
        # 创建摄像头捕获
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            st.error("无法打开摄像头")
            return
            
        # 创建显示区域
        frame_placeholder = st.empty()
        status_placeholder = st.empty()
        
        # 验证状态
        verification_states = ["准备", "请向左转头", "请向右转头", "请保持正脸", "验证完成"]
        current_state = 0
        prev_center = None
        verification_image = None
        state_timer = 0
        left_hold_start = None
        right_hold_start = None
        front_hold_start = None
        left_last_seen_time = None
        right_last_seen_time = None
        front_last_seen_time = None
        
        # 开始验证循环
        start_time = time.time()
        
        while current_state < len(verification_states) - 1:
            ret, frame = cap.read()
            if not ret:
                st.error("摄像头读取失败")
                break
                
            # 翻转图像（镜像效果）
            frame = cv2.flip(frame, 1)
            
            # 检测人脸和头部移动
            current_center, direction, message = st.session_state.face_utils.detect_head_movement(frame, prev_center)
            
            # 更新中心点（即使检测不到人脸也保持上一个位置）
            if current_center is not None:
                prev_center = current_center
            
            # 在图像上绘制人脸框
            faces, _ = st.session_state.face_utils.detect_faces_enhanced(frame)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # 状态机逻辑 - 更宽容的转换条件
            if current_state == 0:  # 准备阶段
                status_text = "请保持正脸朝向摄像头，准备开始验证"
                if direction == "center":
                    state_timer += 1
                    if state_timer > 30:
                        current_state = 1
                        state_timer = 0
                        
            elif current_state == 1:  # 向左转头
                status_text = "请向左转头"
                cond = (direction == "left") or (direction == "unknown" and message == "继续转头动作...")
                now = time.time()
                if cond:
                    left_last_seen_time = now
                    if left_hold_start is None:
                        left_hold_start = now
                    elif now - left_hold_start > 0.8:
                        current_state = 2
                        left_hold_start = None
                        left_last_seen_time = None
                        state_timer = 0
                else:
                    if left_last_seen_time is None or (now - left_last_seen_time > 0.3):
                        left_hold_start = None
                        
            elif current_state == 2:  # 向右转头
                status_text = "请向右转头"
                cond = (direction == "right") or (direction == "unknown" and message == "继续转头动作...")
                now = time.time()
                if cond:
                    right_last_seen_time = now
                    if right_hold_start is None:
                        right_hold_start = now
                    elif now - right_hold_start > 0.8:
                        current_state = 3
                        right_hold_start = None
                        right_last_seen_time = None
                        state_timer = 0
                else:
                    if right_last_seen_time is None or (now - right_last_seen_time > 0.3):
                        right_hold_start = None
                        
            elif current_state == 3:  # 采集正脸进行验证
                status_text = "请保持正脸朝向摄像头，正在验证..."
                is_front, front_message = st.session_state.face_utils.is_front_face(frame)
                now = time.time()
                if is_front:
                    front_last_seen_time = now
                    if front_hold_start is None:
                        front_hold_start = now
                    elif now - front_hold_start > 0.8:
                        verification_image = frame.copy()
                        current_state = 4
                else:
                    if front_last_seen_time is None or (now - front_last_seen_time > 0.3):
                        front_hold_start = None
                    status_text = front_message
            
            # 如果有消息，显示消息内容
            if message and current_state < 3:
                status_text += f" - {message}"
                
            # 显示当前帧
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
            status_placeholder.write(f"状态: {status_text}")
            
            # 超时检查
            if time.time() - start_time > 30:
                st.error("验证超时，请重试")
                break
                
        cap.release()
        
        # 处理验证图像
        if verification_image is not None:
            # 提取人脸特征
            face_data = st.session_state.face_utils.extract_face_features(verification_image)
            
            if face_data is not None:
                # 获取所有用户信息
                users = get_all_users()
                
                if not users:
                    st.error("数据库中没有注册用户")
                    return
                    
                # 使用LBPH模型进行识别 + 直方图二次校验
                user_images = get_all_user_images()
                if not user_images:
                    st.error("数据库中没有可用的人脸图像用于训练")
                    return

                id_to_name = st.session_state.face_utils.train_lbph_model(user_images)
                pred_id, lbph_conf = st.session_state.face_utils.predict_lbph(verification_image)

                if pred_id is None or pred_id not in id_to_name:
                    st.error("未能识别，请调整光照与姿态后重试")
                    return

                # 二次校验：使用数据库中存储的直方图特征与当前图像相似度比较
                users = get_all_users()
                best_match = id_to_name[pred_id]
                stored_features = None
                for uid, uname, feats in users:
                    if uid == pred_id:
                        stored_features = feats
                        break

                hist_similarity = 0.0
                if stored_features is not None:
                    hist_similarity = st.session_state.face_utils.compare_faces(
                        face_data['features'], stored_features
                    )

                # 通过条件：LBPH距离≤70 且 直方图相似度≥90%
                if lbph_conf is not None and lbph_conf <= 70 and hist_similarity >= 90:
                    st.success(f"验证成功！欢迎 {pred_id} {best_match}，LBPH距离: {lbph_conf:.1f}，相似度: {hist_similarity:.1f}%")
                else:
                    st.error(f"验证失败！LBPH距离: {lbph_conf if lbph_conf is not None else 'N/A'}，相似度: {hist_similarity:.1f}%（需要LBPH≤70且相似度≥90%）")
                    st.info(f"最相似用户: {best_match}")
            else:
                st.error("人脸特征提取失败，请重试")
        else:
            st.error("未能采集到有效的验证图像")

def main():
    """主应用程序"""
    st.title("人脸识别系统")
    st.write("基于OpenCV和MySQL的活体检测人脸识别系统")
    
    # 初始化数据库
    init_database()
    
    # 侧边栏选择功能
    option = st.sidebar.selectbox(
        "选择功能",
        ["用户注册", "人脸验证", "系统信息"]
    )
    
    if option == "用户注册":
        register_user()
    elif option == "人脸验证":
        verify_user()
    elif option == "系统信息":
        st.header("系统信息")
        st.write("- 数据库: MySQL (localhost:3306)")
        st.write("- 人脸检测: OpenCV Haar Cascades")
        st.write("- 特征提取: LBP (Local Binary Patterns)")
        st.write("- 活体检测: 左右转头验证")
        st.write("- 匹配策略: LBPH≤70 且 直方图相似度≥90%")
        
        # 显示已注册用户
        users = get_all_users()
        if users:
            st.subheader("已注册用户")
            for _, username, _ in users:
                st.write(f"- {username}")
        else:
            st.write("暂无注册用户")

if __name__ == "__main__":
    main()