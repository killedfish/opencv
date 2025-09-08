import cv2
import numpy as np
import os
from typing import Tuple, Optional, List
import json
from datetime import datetime

class FaceRecognitionUtils:
    def __init__(self):
        # 加载OpenCV的人脸检测器
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        
    def detect_faces(self, frame):
        """检测人脸"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces, gray
    
    def detect_faces_enhanced(self, frame):
        """增强的人脸检测，包括侧脸"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 首先尝试正脸检测
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
        
        # 如果没检测到正脸，尝试侧脸检测
        if len(faces) == 0:
            # 左侧脸检测
            left_faces = self.profile_cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
            
            # 右侧脸检测（翻转图像）
            flipped_gray = cv2.flip(gray, 1)
            right_faces = self.profile_cascade.detectMultiScale(flipped_gray, 1.1, 3, minSize=(30, 30))
            
            # 将右侧脸坐标转换回原图像
            if len(right_faces) > 0:
                width = gray.shape[1]
                for i, (x, y, w, h) in enumerate(right_faces):
                    right_faces[i] = (width - x - w, y, w, h)
            
            # 合并所有检测结果
            all_faces = []
            if len(left_faces) > 0:
                all_faces.extend(left_faces)
            if len(right_faces) > 0:
                all_faces.extend(right_faces)
                
            faces = np.array(all_faces) if all_faces else np.array([])
        
        return faces, gray
    
    def extract_face_features(self, image):
        """提取人脸特征"""
        if image is None:
            return None
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) == 0:
            return None
            
        # 取最大的人脸
        (x, y, w, h) = max(faces, key=lambda face: face[2] * face[3])
        face_roi = gray[y:y+h, x:x+w]
        
        # 调整大小为标准尺寸并做亮度均衡
        face_roi = cv2.resize(face_roi, (200, 200))
        face_roi = cv2.equalizeHist(face_roi)
        
        # 计算LBP特征
        lbp_features = self._calculate_lbp_features(face_roi)
        
        return {
            'features': lbp_features.tolist(),
            'face_region': (x, y, w, h),
            'face_image': face_roi
        }
    
    def _calculate_lbp_features(self, image):
        """计算LBP特征"""
        # 简化的LBP特征提取
        height, width = image.shape
        lbp_image = np.zeros((height-2, width-2), dtype=np.uint8)
        
        for i in range(1, height-1):
            for j in range(1, width-1):
                center = image[i, j]
                code = 0
                code |= (image[i-1, j-1] >= center) << 7
                code |= (image[i-1, j] >= center) << 6
                code |= (image[i-1, j+1] >= center) << 5
                code |= (image[i, j+1] >= center) << 4
                code |= (image[i+1, j+1] >= center) << 3
                code |= (image[i+1, j] >= center) << 2
                code |= (image[i+1, j-1] >= center) << 1
                code |= (image[i, j-1] >= center) << 0
                lbp_image[i-1, j-1] = code
        
        # 计算直方图
        hist, _ = np.histogram(lbp_image.ravel(), bins=256, range=(0, 256))
        # 归一化
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)
        
        return hist
    
    def compare_faces(self, features1, features2, threshold=0.1):
        """比较两个人脸特征（卡方距离 + 指数映射）"""
        if features1 is None or features2 is None:
            return 0.0
            
        # 转换为浮点数组
        feat1 = np.array(features1, dtype=np.float32)
        feat2 = np.array(features2, dtype=np.float32)
        
        # 直方图常用的卡方距离
        eps = 1e-8
        chi2 = 0.5 * np.sum(((feat1 - feat2) ** 2) / (feat1 + feat2 + eps))
        
        # 将距离映射为[0,100]的相似度
        alpha = 7.0  # 可按数据再调
        similarity = float(np.clip(100.0 * np.exp(-alpha * chi2), 0.0, 100.0))
        
        return similarity
    
    def detect_head_movement(self, frame, prev_center=None):
        """检测头部移动（融合正脸/侧脸与位移信息的稳健判定）"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1) 同时检测正脸与左右侧脸
        faces_front = self.face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(30, 30))
        faces_left = self.profile_cascade.detectMultiScale(gray, 1.15, 3, minSize=(30, 30))

        flipped_gray = cv2.flip(gray, 1)
        faces_right_flipped = self.profile_cascade.detectMultiScale(flipped_gray, 1.15, 3, minSize=(30, 30))

        # 将翻转检测到的右侧脸映射回原图坐标
        faces_right = []
        if len(faces_right_flipped) > 0:
            width = gray.shape[1]
            for (x, y, w, h) in faces_right_flipped:
                faces_right.append((width - x - w, y, w, h))

        # 2) 选出当前最大的人脸用于中心点计算
        candidates = []
        if len(faces_front) > 0:
            candidates.extend(list(faces_front))
        if len(faces_left) > 0:
            candidates.extend(list(faces_left))
        if len(faces_right) > 0:
            candidates.extend(list(faces_right))

        if len(candidates) == 0:
            # 没检测到人脸：若有历史中心点则认为在转头过程中
            if prev_center is not None:
                return prev_center, "unknown", "继续转头动作..."
            return None, None, "请面向摄像头"

        (x, y, w, h) = max(candidates, key=lambda f: f[2] * f[3])
        current_center = (x + w // 2, y + h // 2)

        # 3) 依据侧脸/正脸面积占优来判定朝向
        def area_max(faces_arr):
            if faces_arr is None:
                return 0
            try:
                return max([fw * fh for (_, _, fw, fh) in faces_arr]) if len(faces_arr) > 0 else 0
            except Exception:
                return 0

        area_left = area_max(faces_left)
        area_right = area_max(faces_right)
        area_front = area_max(faces_front)

        direction = None
        message = None

        # 侧脸面积显著大于正脸时，判定为转头方向
        if area_left > 0 and area_left >= max(area_right, area_front) * 1.1:
            direction = "left"
            message = "检测到左侧脸"
        elif area_right > 0 and area_right >= max(area_left, area_front) * 1.1:
            direction = "right"
            message = "检测到右侧脸"
        elif area_front > 0 and area_front >= max(area_left, area_right) * 0.9:
            # 正脸主导
            direction = "center"
            message = "正脸位置良好"

        # 4) 若仍不明确，则用位移作为辅助判断
        if direction is None and prev_center is not None:
            dx = current_center[0] - prev_center[0]
            frame_width = frame.shape[1]
            threshold = max(10, frame_width * 0.03)  # 略放宽阈值，提升灵敏度
            if abs(dx) < threshold:
                direction = "center"
                message = "请继续转头以便识别"
            elif dx > threshold:
                direction = "right"
                message = "头部向右转动"
            else:
                direction = "left"
                message = "头部向左转动"

        # 5) 初次检测或仍不明确的兜底
        if direction is None:
            if prev_center is None:
                return current_center, "center", "请保持正脸朝向摄像头"
            else:
                direction = "center"
                message = "正脸位置良好"

        return current_center, direction, message
    
    def save_face_image(self, image, username, image_dir="face_images"):
        """保存人脸图像"""
        if not os.path.exists(image_dir):
            os.makedirs(image_dir)
            
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{ts}.jpg"
        filepath = os.path.join(image_dir, filename)
        
        cv2.imwrite(filepath, image)
        return filepath
    
    def is_front_face(self, frame):
        """判断是否为正脸"""
        faces, gray = self.detect_faces(frame)
        
        if len(faces) == 0:
            return False, "未检测到人脸"
            
        # 简单的正脸判断：检查人脸的宽高比
        (x, y, w, h) = max(faces, key=lambda face: face[2] * face[3])
        aspect_ratio = w / h
        
        # 正脸的宽高比通常在0.7-1.3之间
        if 0.7 <= aspect_ratio <= 1.3:
            return True, "检测到正脸"
        else:
            return False, "请保持正脸朝向摄像头"

    def preprocess_face(self, image):
        """预处理并提取最大人脸ROI（灰度、缩放、均衡）"""
        if image is None:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) == 0:
            return None
        (x, y, w, h) = max(faces, key=lambda face: face[2] * face[3])
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (200, 200))
        roi = cv2.equalizeHist(roi)
        return roi

    def train_lbph_model(self, user_image_records):
        """使用用户的人脸图像训练LBPH模型。user_image_records: [(id, username, path), ...]"""
        images = []
        labels = []
        id_to_name = {}
        for user_id, username, path in user_image_records:
            if not path or not os.path.exists(path):
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            roi = self.preprocess_face(img)
            if roi is None:
                continue
            images.append(roi)
            labels.append(int(user_id))
            id_to_name[int(user_id)] = username
        if images:
            try:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            except Exception:
                pass
            self.recognizer.train(images, np.array(labels))
        return id_to_name

    def predict_lbph(self, image):
        """对单张图像进行LBPH识别，返回(user_id, confidence)。confidence越小越好。"""
        if image is None:
            return None, None
        roi = self.preprocess_face(image)
        if roi is None:
            return None, None
        try:
            label, confidence = self.recognizer.predict(roi)
            return int(label), float(confidence)
        except Exception:
            return None, None

        def preprocess_face(self, image):
            """预处理并提取最大人脸ROI（灰度、缩放、均衡）"""
            if image is None:
                return None
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            if len(faces) == 0:
                return None
            (x, y, w, h) = max(faces, key=lambda face: face[2] * face[3])
            roi = gray[y:y+h, x:x+w]
            roi = cv2.resize(roi, (200, 200))
            roi = cv2.equalizeHist(roi)
            return roi

        def train_lbph_model(self, user_image_records):
            """使用用户的人脸图像训练LBPH模型。user_image_records: [(id, username, path), ...]"""
            images = []
            labels = []
            id_to_name = {}
            for user_id, username, path in user_image_records:
                if not path or not os.path.exists(path):
                    continue
                img = cv2.imread(path)
                if img is None:
                    continue
                roi = self.preprocess_face(img)
                if roi is None:
                    continue
                images.append(roi)
                labels.append(int(user_id))
                id_to_name[int(user_id)] = username
            if images:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.train(images, np.array(labels))
            return id_to_name

        def predict_lbph(self, image):
            """对单张图像进行LBPH识别，返回(user_id, confidence)。confidence越小越好。"""
            if image is None:
                return None, None
            roi = self.preprocess_face(image)
            if roi is None:
                return None, None
            try:
                label, confidence = self.recognizer.predict(roi)
                return int(label), float(confidence)
            except Exception:
                return None, None