# from ultralytics import YOLO
# import cv2
# from utils import get_center_of_bbox, measure_distance

# class PlayerTracker:
#     def __init__(self, model_path):
#         self.model = YOLO(model_path)

#     def choose_and_filter_players(self, court_keypoints, player_detections):
#         search_frames = player_detections[:min(50, len(player_detections))]
#         player_dections_best_frame = max(
#             search_frames,
#             key=lambda x: len(x)
#         )
#         chosen_players = self.choose_players(court_keypoints, player_dections_best_frame)
#         filtered_player_detections = []
#         for player_dict in player_detections:
#             filtered_player_dict = {track_id: bbox for track_id, bbox in player_dict.items() if track_id in chosen_players}
#             filtered_player_detections.append(filtered_player_dict)
#         return filtered_player_detections


#     def choose_players(self, court_keypoints, player_dict):
#         distances = []    
#         for track_id, bbox in player_dict.items():
#             player_center = get_center_of_bbox(bbox)

#             min_distance = float('inf')
#             for iter in range(0, len(court_keypoints), 2):
#                 court_keypoint = (court_keypoints[iter], court_keypoints[iter+1])
#                 distance = measure_distance(court_keypoint, player_center)
#                 if distance < min_distance:
#                     min_distance = distance
#             distances.append((track_id, min_distance))

#         #sort the distances in ascending order
#         distances.sort(key= lambda x: x[1])

#         #Choose the first 2 tracks
#         chosen_players = [distances[0][0], distances[1][0]]
#         return chosen_players


#     def detect_frames(self, frames):
#         player_detections = []

#         for frame in frames:
#             player_dict = self.detect_frame(frame)
#             player_detections.append(player_dict)

#         return player_detections

#     def detect_frame(self, frame):
#         results = self.model.track(frame, persist=True)[0]
#         # print(results)
#         id_name_dict = results.names

#         player_dict = {}
#         for box in results.boxes:
#             # print(box)
#             # xmin, ymin, xmax, ymax = map(int, box.xyxy.tolist()[0])
#             # print(xmin, ymin, xmax, ymax)
#             # break
#             track_id = int(box.id.tolist()[0])
#             result = box.xyxy.tolist()[0]
#             object_cls_id = box.cls.tolist()[0]
#             object_cls_name = id_name_dict[object_cls_id]
#             if object_cls_name == 'person':
#                 player_dict[track_id] = result
#         return player_dict

#     def draw_bboxes(self, video_frames, player_detections):
#         output_video_frames = []
#         for frame, player_dict in zip(video_frames, player_detections):
#             # Draw bounding boxes
#             for track_id, bbox in player_dict.items():
#                 xmin, ymin, xmax, ymax = map(int, bbox)
#                 cv2.putText(frame, f"Player ID: {track_id}",(xmin, max(ymin-10, 0)),cv2.FONT_HERSHEY_SIMPLEX, 0.9, (164, 117, 229), 2)
#                 cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (164, 117, 229), 2)
#             output_video_frames.append(frame)
#         return output_video_frames

from ultralytics import YOLO
import cv2
import numpy as np
from utils import get_center_of_bbox, measure_distance
import pandas as pd

class PlayerTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def choose_and_filter_players(self, court_keypoints, player_detections):
        search_frames = player_detections[:min(50, len(player_detections))]
        player_dections_best_frame = max(
            search_frames,
            key=lambda x: len(x)
        )
        chosen_players = self.choose_players(court_keypoints, player_dections_best_frame)
        filtered_player_detections = []
        for player_dict in player_detections:
            # player_dict chứa các cấu trúc {'bbox': [...], 'mask': [...]}
            filtered_player_dict = {track_id: data for track_id, data in player_dict.items() if track_id in chosen_players}
            filtered_player_detections.append(filtered_player_dict)
        return filtered_player_detections

    def choose_players(self, court_keypoints, player_dict):
        distances = []    
        for track_id, data in player_dict.items():
            bbox = data['bbox'] # Lấy bbox để tính khoảng cách tới sân
            player_center = get_center_of_bbox(bbox)

            min_distance = float('inf')
            for iter in range(0, len(court_keypoints), 2):
                court_keypoint = (court_keypoints[iter], court_keypoints[iter+1])
                distance = measure_distance(court_keypoint, player_center)
                if distance < min_distance:
                    min_distance = distance
            distances.append((track_id, min_distance))

        distances.sort(key=lambda x: x[1])
        chosen_players = [distances[0][0], distances[1][0]]
        return chosen_players

    def detect_frames(self, frames):
        player_detections = []
        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)
        return player_detections

    def detect_frame(self, frame):
        # Dùng track với model segmentation (ví dụ yolov8n-seg.pt)
        results = self.model.track(frame, persist=True)[0]
        id_name_dict = results.names

        player_dict = {}
        
        # Kiểm tra xem kết quả có boxes, track id và masks không
        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()
            
            # Lấy masks nếu mô hình hỗ trợ segmentation
            masks = results.masks.xy if results.masks is not None else None

            for i, box in enumerate(boxes):
                object_cls_id = int(classes[i])
                object_cls_name = id_name_dict[object_cls_id]
                
                if object_cls_name == 'person':
                    track_id = int(track_ids[i])
                    bbox = box.tolist()
                    
                    # Lấy tọa độ polygon của mask nếu có
                    mask_polygon = masks[i] if masks is not None and i < len(masks) else None

                    player_dict[track_id] = {
                        'bbox': bbox,
                        'mask': mask_polygon
                    }
                    
        return player_dict

    def interpolate_player_positions(self, player_detections):
        """
        Nội suy tọa độ bounding box và mask của player nếu bị mất dấu ở một vài frame.
        """
        # Lấy danh sách tất cả các track_id duy nhất xuất hiện trong toàn bộ video
        all_track_ids = set()
        for player_dict in player_detections:
            all_track_ids.update(player_dict.keys())
            
        # Tạo cấu trúc lưu trữ riêng theo từng track_id qua các frame để dễ xử lý bằng pandas
        interpolated_detections = [{} for _ in range(len(player_detections))]
        
        for track_id in all_track_ids:
            frames_x1, frames_y1, frames_x2, frames_y2 = [], [], [], []
            masks_list = []
            
            # Thu thập dữ liệu qua từng frame cho track_id hiện tại
            for player_dict in player_detections:
                if track_id in player_dict:
                    bbox = player_dict[track_id]['bbox']
                    mask = player_dict[track_id]['mask']
                    frames_x1.append(bbox[0])
                    frames_y1.append(bbox[1])
                    frames_x2.append(bbox[2])
                    frames_y2.append(bbox[3])
                    masks_list.append(mask)
                else:
                    frames_x1.append(np.nan)
                    frames_y1.append(np.nan)
                    frames_x2.append(np.nan)
                    frames_y2.append(np.nan)
                    masks_list.append(None)
                    
            # Dùng pandas để nội suy tuyến tính (linear interpolation)
            df = pd.DataFrame({
                'x1': frames_x1, 'y1': frames_y1, 
                'x2': frames_x2, 'y2': frames_y2
            })
            
            # Giới hạn nội suy tối đa liên tiếp (ví dụ: mất tích quá 30 frame thì không cố nội suy nữa)
            df = df.interpolate(method='linear', limit=30, limit_direction='both')
            
            # Gán ngược lại dữ liệu đã được lấp đầy vào danh sách mới
            for i in range(len(player_detections)):
                if not np.isnan(df['x1'].iloc[i]):
                    interpolated_bbox = [
                        float(df['x1'].iloc[i]), 
                        float(df['y1'].iloc[i]), 
                        float(df['x2'].iloc[i]), 
                        float(df['y2'].iloc[i])
                    ]
                    
                    # Nếu frame đó thực tế không có mask nhưng có bbox nội suy, 
                    # ta có thể tận dụng mask gần nhất trước đó (nếu có)
                    mask = masks_list[i]
                    if mask is None:
                        # Tìm mask hợp lệ gần nhất trong danh sách
                        for j in range(i - 1, -1, -1):
                            if masks_list[j] is not None:
                                mask = masks_list[j]
                                break
                        if mask is None:
                            for j in range(i + 1, len(masks_list)):
                                if masks_list[j] is not None:
                                    mask = masks_list[j]
                                    break
                                    
                    interpolated_detections[i][track_id] = {
                        'bbox': interpolated_bbox,
                        'mask': mask
                    }
                    
        return interpolated_detections
    
    def draw_bboxes(self, video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            # Tạo một bản sao để vẽ hiệu ứng trong suốt (nếu muốn làm mask mờ ảo)
            overlay = frame.copy()
            
            for track_id, data in player_dict.items():
                bbox = data['bbox']
                mask = data['mask']
                xmin, ymin, xmax, ymax = map(int, bbox)
                
                # 1. Vẽ Segmentation Mask (Tô màu vùng người chơi và vẽ viền)
                if mask is not None and len(mask) > 0:
                    pts = np.array(mask, dtype=np.int32)
                    # Tô màu trong suốt lên vùng segmentation
                    cv2.fillPoly(overlay, [pts], (164, 117, 229))
                    # Vẽ đường viền bao quanh segmentation
                    cv2.polylines(frame, [pts], isClosed=True, color=(255, 255, 255), thickness=2)

                # 2. Vẽ Bounding box và Text ID như cũ
                cv2.putText(frame, f"Player ID: {track_id}", (xmin, max(ymin-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (164, 117, 229), 2)
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (164, 117, 229), 2)
            
            # Trộn lớp overlay trong suốt vào frame chính (độ mờ 0.4)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
            
            output_video_frames.append(frame)
        return output_video_frames