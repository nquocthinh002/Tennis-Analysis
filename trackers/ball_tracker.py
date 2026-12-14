from ultralytics import YOLO 
import cv2
import pandas as pd
from scipy.signal import savgol_filter, find_peaks
import numpy as np
from utils import get_center_of_bbox

class BallTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def interpolate_ball_positions(self, ball_positions):
            ball_positions = [x.get(1, []) for x in ball_positions]
            #convert the list to pandas dataframe
            df_ball_positions = pd.DataFrame(ball_positions, columns=['xmin', 'ymin', 'xmax', 'ymax'])
    
            #interpolate the missing values
            df_ball_positions = df_ball_positions.interpolate().bfill()
    
            ball_positions = [{1:x} for x in df_ball_positions.to_numpy().tolist()]
            return ball_positions

    def detect_frames(self, frames):
        ball_detections = []

        for frame in frames:
            ball_dict = self.detect_frame(frame)
            ball_detections.append(ball_dict)
        return ball_detections

    def detect_frame(self, frame):
        results = self.model.predict(frame, conf=0.15)[0]
        # print(results)
        # print(results.boxes)

        ball_dict = {}
        for box in results.boxes:
            result = box.xyxy.tolist()[0]
            ball_dict[1] = result
        
        return ball_dict

    # def detect_bounces(self, ball_detections):
    #     centers = []
    #     for ball_dict in ball_detections:
    #         if 1 not in ball_dict:
    #             centers.append(None)
    #             continue
    #         center_xy = get_center_of_bbox(ball_dict[1])
    #         centers.append(center_xy)
    #     x = np.array([p[0] for p in centers])
    #     y = np.array([p[1] for p in centers])

    #     # window phải lẻ
    #     window = min(11, len(y))
    #     if window % 2 == 0:
    #         window -= 1

    #     if window < 5:
    #         return []

    #     # làm mượt
    #     y_smooth = savgol_filter(y, window_length=window, polyorder=2)
    #     # đạo hàm bậc 1
    #     vy = savgol_filter(y, window_length=window, polyorder=2, deriv=1)

    #     bounce_frames = []
    #     for i in range(1, len(vy)-1):
    #         # đổi chiều từ đi xuống sang đi lên
    #         if vy[i-1] > 0 and vy[i+1] < 0:
    #             bounce_frames.append((i, (int(x[i]), int(y_smooth[i]))))
    #     return bounce_frames

    def detect_bounces(self, ball_detections):
        centers = []
        for ball_dict in ball_detections:
            if 1 not in ball_dict:
                centers.append(None)
            else:
                centers.append(get_center_of_bbox(ball_dict[1]))

        x = np.array([
            p[0] if p is not None else np.nan
            for p in centers
        ], dtype=np.float32)

        y = np.array([
            p[1] if p is not None else np.nan
            for p in centers
        ], dtype=np.float32)

        valid = ~np.isnan(x)

        if valid.sum() < 10:
            return []

        frames = np.arange(len(x))

        x = np.interp(frames, frames[valid], x[valid])
        y = np.interp(frames, frames[valid], y[valid])

        window = min(11, len(x))
        if window % 2 == 0:
            window -= 1

        if window < 5:
            return []

        x = savgol_filter(x, window, 2)
        y = savgol_filter(y, window, 2)

        bounce_frames = []

        for i in range(5, len(x) - 5):
            p_prev = np.array([x[i-3], y[i-3]])
            p_curr = np.array([x[i],   y[i]])
            p_next = np.array([x[i+3], y[i+3]])
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)

            if norm1 < 1 or norm2 < 1:
                continue

            cos_angle = np.dot(v1, v2) / (norm1 * norm2)
            cos_angle = np.clip(cos_angle, -1, 1)

            angle = np.degrees(np.arccos(cos_angle))

            # Bounce: đổi góc vừa phải
            if 10 < angle < 60:
                bounce_frames.append(
                    (
                        i,
                        (int(x[i]), int(y[i]))
                    )
                )

        # NMS theo thời gian
        filtered = []
        last_frame = -999
        for frame, point in bounce_frames:
            if frame - last_frame < 8:
                continue
            filtered.append((frame, point))
            last_frame = frame

        return filtered
    
    def draw_bboxes(self, video_frames, ball_detections):
        output_video_frames = []
        for frame, ball_dict in zip(video_frames, ball_detections):
            #Draw Bounding Boxes
            for track_id, bbox in ball_dict.items():
                xmin, ymin, xmax, ymax = map(int, bbox)
                cv2.putText(frame, f"Ball ID: {track_id}", (xmin, max(ymin-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            output_video_frames.append(frame)

        return output_video_frames
    
    def draw_tennis_effect(self, video_frames, ball_detections, trail_length=15):
        output_video_frames = []

        ball_centers = []

        for ball_dict in ball_detections:
            if 1 in ball_dict:
                center_xy = get_center_of_bbox(ball_dict[1])
                ball_centers.append(center_xy)
            else:
                ball_centers.append(None)

        for frame_idx, frame in enumerate(video_frames):

            start_idx = max(0, frame_idx - trail_length)

            previous_point = None

            for i in range(start_idx, frame_idx + 1):
                point = ball_centers[i]
                if point is None:
                    continue
                if previous_point is not None:
                    age = i - start_idx + 1
                    thickness = max(1, age // 3)
                    cv2.line(frame, previous_point, point, (0, 255, 255), thickness)
                previous_point = point
            current_point = ball_centers[frame_idx]

            if current_point is not None:
                cv2.circle(frame, current_point, 12, (0, 255, 255), 2)
                cv2.circle(frame, current_point, 8, (0, 255, 255), -1)
                cv2.circle(frame, current_point, 3, (255, 255, 255), -1)
            output_video_frames.append(frame)
        return output_video_frames

    def find_zone(self, bounce_point, zones):
        for zone in zones:
            inside = cv2.pointPolygonTest(np.array(zone, dtype=np.int32), bounce_point, False)
            if inside >= 0:
                return zone
        return None

    def draw_bounce_effect(self, video_frames, bounce_frames, zones, duration=12):
            
        for bounce_frame, bounce_point in bounce_frames:
            hit_zone = self.find_zone(bounce_point, zones)
            if hit_zone is None:
                continue

            for age in range(duration):
                frame_idx = bounce_frame + age
                if frame_idx >= len(video_frames):
                    break

                frame = video_frames[frame_idx]
                alpha = 0.45 * (1 - age / duration)
                overlay = frame.copy()
                cv2.fillPoly(overlay, [np.array(hit_zone, dtype=np.int32)], (0, 0, 255))
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        return video_frames