import cv2
import sys
import numpy as np
import pandas as pd

sys.path.append('../')
import constants
from utils import convert_meters_to_pixel_distance, get_center_of_bbox, get_height_of_bbox, get_closest_keypoint_index, measure_distance, convert_pixel_distance_to_meters, measure_xy_distance

class MiniCourt():
    def __init__(self, frame):
        self.drawing_reactangle_width = 250
        self.drawing_reactangle_height = 500
        self.buffer = 50
        self.padding_court = 20

        self.set_canvas_background_box_position(frame)
        self.set_mini_court_position()
        self.set_court_drawing_keypoints()
        self.set_court_lines()


    def convert_meters_to_pixels(self, meters):
        return convert_meters_to_pixel_distance(meters, constants.DOUBLE_LINE_WIDTH, self.court_drawing_width)

    def set_court_drawing_keypoints(self):
        drawing_keypoints = [0]*28
        #point0
        drawing_keypoints[0] = int(self.court_start_x)
        drawing_keypoints[1] = int(self.court_start_y)
        #point1
        drawing_keypoints[2] = int(self.court_end_x)
        drawing_keypoints[3] = int(self.court_start_y)
        #point2
        drawing_keypoints[4] = int(self.court_start_x)
        drawing_keypoints[5] = int(self.court_start_y + self.convert_meters_to_pixels(constants.HALF_COURT_LINE_HEIGHT*2))
        # point 3
        drawing_keypoints[6] = drawing_keypoints[0] + self.court_drawing_width
        drawing_keypoints[7] = drawing_keypoints[5] 
        # #point 4
        drawing_keypoints[8] = drawing_keypoints[0] +  self.convert_meters_to_pixels(constants.DOUBLE_ALLY_DIFFERENCE)
        drawing_keypoints[9] = drawing_keypoints[1] 
        # #point 5
        drawing_keypoints[10] = drawing_keypoints[4] + self.convert_meters_to_pixels(constants.DOUBLE_ALLY_DIFFERENCE)
        drawing_keypoints[11] = drawing_keypoints[5] 
        # #point 6
        drawing_keypoints[12] = drawing_keypoints[2] - self.convert_meters_to_pixels(constants.DOUBLE_ALLY_DIFFERENCE)
        drawing_keypoints[13] = drawing_keypoints[3] 
        # #point 7
        drawing_keypoints[14] = drawing_keypoints[6] - self.convert_meters_to_pixels(constants.DOUBLE_ALLY_DIFFERENCE)
        drawing_keypoints[15] = drawing_keypoints[7] 
        # #point 8
        drawing_keypoints[16] = drawing_keypoints[8] 
        drawing_keypoints[17] = drawing_keypoints[9] + self.convert_meters_to_pixels(constants.NO_MANS_LAND_HEIGHT)
        # # #point 9
        drawing_keypoints[18] = drawing_keypoints[16] + self.convert_meters_to_pixels(constants.SINGLE_LINE_WIDTH)
        drawing_keypoints[19] = drawing_keypoints[17] 
        # #point 10
        drawing_keypoints[20] = drawing_keypoints[10] 
        drawing_keypoints[21] = drawing_keypoints[11] - self.convert_meters_to_pixels(constants.NO_MANS_LAND_HEIGHT)
        # # #point 11
        drawing_keypoints[22] = drawing_keypoints[20] +  self.convert_meters_to_pixels(constants.SINGLE_LINE_WIDTH)
        drawing_keypoints[23] = drawing_keypoints[21] 
        # # #point 12
        drawing_keypoints[24] = int((drawing_keypoints[16] + drawing_keypoints[18])/2)
        drawing_keypoints[25] = drawing_keypoints[17] 
        # # #point 13
        drawing_keypoints[26] = int((drawing_keypoints[20] + drawing_keypoints[22])/2)
        drawing_keypoints[27] = drawing_keypoints[21] 

        self.drawing_keypoints = [int(x) for x in drawing_keypoints]

    def set_court_lines(self):
        self.lines = [
            (0, 2),
            (4, 5),
            (6,7),
            (1,3),
            
            (0,1),
            (8,9),
            (10,11),
            (10,11),
            (2,3)
        ]

    def set_mini_court_position(self):
        self.court_start_x = self.start_x + self.padding_court
        self.court_start_y = self.start_y + self.padding_court
        self.court_end_x = self.end_x - self.padding_court
        self.court_end_y = self.end_y - self.padding_court
        self.court_drawing_width = self.court_end_x - self.court_start_x

    def set_canvas_background_box_position(self, frame):
        frame = frame.copy()

        self.end_x = frame.shape[1] - self.buffer
        self.start_x = self.end_x - self.drawing_reactangle_width

        self.end_y = self.buffer + self.drawing_reactangle_height
        self.start_y = self.buffer

    def get_mini_court_coordinates(self,
                                   object_position,
                                   closest_key_point, 
                                   closest_key_point_index, 
                                   player_height_in_pixels,
                                   player_height_in_meters
                                   ):
        
        distance_from_keypoint_x_pixels, distance_from_keypoint_y_pixels = measure_xy_distance(object_position, closest_key_point)

        # Conver pixel distance to meters
        distance_from_keypoint_x_meters = convert_pixel_distance_to_meters(distance_from_keypoint_x_pixels,
                                                                           player_height_in_meters,
                                                                           player_height_in_pixels
                                                                           )
        distance_from_keypoint_y_meters = convert_pixel_distance_to_meters(distance_from_keypoint_y_pixels,
                                                                                player_height_in_meters,
                                                                                player_height_in_pixels
                                                                          )
        
        # Convert to mini court coordinates
        mini_court_x_distance_pixels = self.convert_meters_to_pixels(distance_from_keypoint_x_meters)
        mini_court_y_distance_pixels = self.convert_meters_to_pixels(distance_from_keypoint_y_meters)
        closest_mini_coourt_keypoint = ( self.drawing_keypoints[closest_key_point_index*2],
                                        self.drawing_keypoints[closest_key_point_index*2+1]
                                        )
        
        mini_court_player_position = (closest_mini_coourt_keypoint[0]+mini_court_x_distance_pixels,
                                      closest_mini_coourt_keypoint[1]+mini_court_y_distance_pixels
                                        )

        return  mini_court_player_position

    def smooth_ball_positions(self, output_ball_boxes):
        """
        Làm mượt quỹ đạo bóng bằng nội suy tuyến tính và bộ lọc trung bình trượt (Moving Average)
        """
        # Chuyển đổi dữ liệu danh sách dict thành dạng mảng X, Y theo từng frame
        ball_x = []
        ball_y = []
        
        for frame_dict in output_ball_boxes:
            if 1 in frame_dict:
                ball_x.append(frame_dict[1][0])
                ball_y.append(frame_dict[1][1])
            else:
                ball_x.append(np.nan)
                ball_y.append(np.nan)
                
        # Dùng pandas để xử lý chuỗi thời gian (time-series / frames)
        df = pd.DataFrame({'x': ball_x, 'y': ball_y})
        
        # Bước 1: Nội suy tuyến tính để lấp đầy các khoảng trống mất bóng ngắn (interpolate)
        df['x'] = df['x'].interpolate(method='linear', limit_direction='both')
        df['y'] = df['y'].interpolate(method='linear', limit_direction='both')
        
        # Bước 2: Làm mượt bằng Moving Average (Cửa sổ trượt window=5 hoặc 7 frame)
        # Giúp loại bỏ hiện tượng giật cục
        df['x'] = df['x'].rolling(window=5, min_periods=1, center=True).mean()
        df['y'] = df['y'].rolling(window=5, min_periods=1, center=True).mean()
        
        # Chuyển đổi ngược lại thành định dạng output_ball_boxes ban đầu
        smoothed_ball_boxes = []
        for i in range(len(output_ball_boxes)):
            if not np.isnan(df['x'].iloc[i]) and not np.isnan(df['y'].iloc[i]):
                smoothed_ball_boxes.append({1: (int(df['x'].iloc[i]), int(df['y'].iloc[i]))})
            else:
                smoothed_ball_boxes.append({})
                
        return smoothed_ball_boxes

    # def convert_bounding_boxes_to_mini_court_coordinates(self, player_boxes, ball_boxes, original_court_key_points):
    #     player_heights = {
    #         2: constants.PLAYER_1_HEIGHT_METERS,
    #         4: constants.PLAYER_2_HEIGHT_METERS
    #     }

    #     output_player_boxes = []
    #     output_ball_boxes = []

    #     for frame_num, player_bbox in enumerate(player_boxes):
    #         output_player_bboxes_dict = {}
            
    #         # --- 1. XỬ LÝ NGƯỜI CHƠI CHO FRAME NÀY ---
    #         for player_id, bbox in player_bbox.items():
    #             foot_position = get_center_of_bbox(bbox)

    #             # Lấy keypoint gần nhất
    #             closest_key_point_index = get_closest_keypoint_index(foot_position, original_court_key_points, [0, 2, 12, 13])
    #             closest_key_point = (original_court_key_points[closest_key_point_index*2], 
    #                                  original_court_key_points[closest_key_point_index*2+1])

    #             # Tính chiều cao người chơi (có phòng ngừa thiếu frame bằng forward fill)
    #             frame_index_min = max(0, frame_num - 20)
    #             frame_index_max = min(len(player_boxes), frame_num + 50)
                
    #             bboxes_heights_in_pixels = []
    #             last_valid_height = None
                
    #             for i in range(frame_index_min, frame_index_max):
    #                 if i < len(player_boxes) and player_id in player_boxes[i]:
    #                     h = get_height_of_bbox(player_boxes[i][player_id])
    #                     bboxes_heights_in_pixels.append(h)
    #                     last_valid_height = h
    #                 else:
    #                     if last_valid_height is not None:
    #                         bboxes_heights_in_pixels.append(last_valid_height)
                
    #             if not bboxes_heights_in_pixels:
    #                 max_player_height_in_pixels = get_height_of_bbox(bbox)
    #             else:
    #                 max_player_height_in_pixels = max(bboxes_heights_in_pixels)

    #             target_height = player_heights.get(player_id, constants.PLAYER_1_HEIGHT_METERS)

    #             mini_court_player_position = self.get_mini_court_coordinates(
    #                 foot_position,
    #                 closest_key_point, 
    #                 closest_key_point_index, 
    #                 max_player_height_in_pixels,
    #                 target_height
    #             )
    #             output_player_bboxes_dict[player_id] = mini_court_player_position

    #         output_player_boxes.append(output_player_bboxes_dict)

    #         # --- 2. XỬ LÝ BÓNG CHO FRAME NÀY (Đảm bảo luôn append đúng 1 lần/frame) ---
    #         output_ball_bboxes_dict = {}
    #         if frame_num < len(ball_boxes) and ball_boxes[frame_num]:
    #             ball_box = ball_boxes[frame_num].get(1, None)
                
    #             if ball_box is not None and len(player_bbox) > 0:
    #                 ball_position = get_center_of_bbox(ball_box)
    #                 # Tìm người chơi gần bóng nhất để mượn chiều cao chuẩn quy đổi tỷ lệ
    #                 closest_player_id = min(player_bbox.keys(), key=lambda x: measure_distance(ball_position, get_center_of_bbox(player_bbox[x])))
    #                 target_height = player_heights.get(closest_player_id, constants.PLAYER_1_HEIGHT_METERS)
                    
    #                 # Lấy chiều cao của người chơi đó
    #                 frame_index_min = max(0, frame_num - 20)
    #                 frame_index_max = min(len(player_boxes), frame_num + 50)
    #                 bboxes_heights_in_pixels = []
    #                 last_valid_height = None
    #                 for i in range(frame_index_min, frame_index_max):
    #                     if i < len(player_boxes) and closest_player_id in player_boxes[i]:
    #                         h = get_height_of_bbox(player_boxes[i][closest_player_id])
    #                         bboxes_heights_in_pixels.append(h)
    #                         last_valid_height = h
    #                     else:
    #                         if last_valid_height is not None:
    #                             bboxes_heights_in_pixels.append(last_valid_height)
                    
    #                 max_player_height_in_pixels = max(bboxes_heights_in_pixels) if bboxes_heights_in_pixels else 100.0

    #                 closest_key_point_index = get_closest_keypoint_index(ball_position, original_court_key_points, [0, 2, 12, 13])
    #                 closest_key_point = (original_court_key_points[closest_key_point_index*2], 
    #                                      original_court_key_points[closest_key_point_index*2+1])
                    
    #                 mini_court_ball_position = self.get_mini_court_coordinates(
    #                     ball_position,
    #                     closest_key_point, 
    #                     closest_key_point_index, 
    #                     max_player_height_in_pixels,
    #                     target_height
    #                 )
    #                 output_ball_bboxes_dict[1] = mini_court_ball_position

    #         output_ball_boxes.append(output_ball_bboxes_dict)

    #     # làm mượt tọa độ bóng
    #     output_ball_boxes = self.smooth_ball_positions(output_ball_boxes)

    #     return output_player_boxes, output_ball_boxes
    
    def convert_bounding_boxes_to_mini_court_coordinates_seg(self, player_boxes, ball_boxes, original_court_key_points):
        player_heights = {
            2: constants.PLAYER_1_HEIGHT_METERS,
            4: constants.PLAYER_2_HEIGHT_METERS
        }

        output_player_boxes = []
        output_ball_boxes = []

        for frame_num, player_bbox in enumerate(player_boxes):
            output_player_bboxes_dict = {}
            
            # --- 1. XỬ LÝ NGƯỜI CHƠI CHO FRAME NÀY ---
            for player_id, data in player_bbox.items():
                # Lấy đúng mảng bbox [xmin, ymin, xmax, ymax] từ dictionary của player_tracker
                bbox = data['bbox'] if isinstance(data, dict) and 'bbox' in data else data
                
                foot_position = get_center_of_bbox(bbox)

                # Lấy keypoint gần nhất
                closest_key_point_index = get_closest_keypoint_index(foot_position, original_court_key_points, [0, 2, 12, 13])
                closest_key_point = (original_court_key_points[closest_key_point_index*2], 
                                     original_court_key_points[closest_key_point_index*2+1])

                # Tính chiều cao người chơi (có phòng ngừa thiếu frame bằng forward fill)
                frame_index_min = max(0, frame_num - 20)
                frame_index_max = min(len(player_boxes), frame_num + 50)
                
                bboxes_heights_in_pixels = []
                last_valid_height = None
                
                for i in range(frame_index_min, frame_index_max):
                    if i < len(player_boxes) and player_id in player_boxes[i]:
                        p_data = player_boxes[i][player_id]
                        p_bbox = p_data['bbox'] if isinstance(p_data, dict) and 'bbox' in p_data else p_data
                        h = get_height_of_bbox(p_bbox)
                        bboxes_heights_in_pixels.append(h)
                        last_valid_height = h
                    else:
                        if last_valid_height is not None:
                            bboxes_heights_in_pixels.append(last_valid_height)
                
                if not bboxes_heights_in_pixels:
                    max_player_height_in_pixels = get_height_of_bbox(bbox)
                else:
                    max_player_height_in_pixels = max(bboxes_heights_in_pixels)

                target_height = player_heights.get(player_id, constants.PLAYER_1_HEIGHT_METERS)

                mini_court_player_position = self.get_mini_court_coordinates(
                    foot_position,
                    closest_key_point, 
                    closest_key_point_index, 
                    max_player_height_in_pixels,
                    target_height
                )
                output_player_bboxes_dict[player_id] = mini_court_player_position

            output_player_boxes.append(output_player_bboxes_dict)

            # --- 2. XỬ LÝ BÓNG CHO FRAME NÀY ---
            output_ball_bboxes_dict = {}
            if frame_num < len(ball_boxes) and ball_boxes[frame_num]:
                ball_box = ball_boxes[frame_num].get(1, None)
                
                if ball_box is not None and len(player_bbox) > 0:
                    ball_position = get_center_of_bbox(ball_box)
                    
                    # Lấy center của player để tìm người gần bóng nhất
                    closest_player_id = min(
                        player_bbox.keys(), 
                        key=lambda x: measure_distance(
                            ball_position, 
                            get_center_of_bbox(player_bbox[x]['bbox'] if isinstance(player_bbox[x], dict) and 'bbox' in player_bbox[x] else player_bbox[x])
                        )
                    )
                    target_height = player_heights.get(closest_player_id, constants.PLAYER_1_HEIGHT_METERS)
                    
                    frame_index_min = max(0, frame_num - 20)
                    frame_index_max = min(len(player_boxes), frame_num + 50)
                    bboxes_heights_in_pixels = []
                    last_valid_height = None
                    for i in range(frame_index_min, frame_index_max):
                        if i < len(player_boxes) and closest_player_id in player_boxes[i]:
                            p_data = player_boxes[i][closest_player_id]
                            p_bbox = p_data['bbox'] if isinstance(p_data, dict) and 'bbox' in p_data else p_data
                            h = get_height_of_bbox(p_bbox)
                            bboxes_heights_in_pixels.append(h)
                            last_valid_height = h
                        else:
                            if last_valid_height is not None:
                                bboxes_heights_in_pixels.append(last_valid_height)
                    
                    max_player_height_in_pixels = max(bboxes_heights_in_pixels) if bboxes_heights_in_pixels else 100.0

                    closest_key_point_index = get_closest_keypoint_index(ball_position, original_court_key_points, [0, 2, 12, 13])
                    closest_key_point = (original_court_key_points[closest_key_point_index*2], 
                                         original_court_key_points[closest_key_point_index*2+1])
                    
                    mini_court_ball_position = self.get_mini_court_coordinates(
                        ball_position,
                        closest_key_point, 
                        closest_key_point_index, 
                        max_player_height_in_pixels,
                        target_height
                    )
                    output_ball_bboxes_dict[1] = mini_court_ball_position

            output_ball_boxes.append(output_ball_bboxes_dict)

        # Làm mượt tọa độ bóng nếu có hàm smooth_ball_positions
        if hasattr(self, 'smooth_ball_positions'):
            output_ball_boxes = self.smooth_ball_positions(output_ball_boxes)

        return output_player_boxes, output_ball_boxes
    
    def draw_mini_court(self, frames):
        outputs = []
        for frame in frames:
            frame = self.draw_background_rectangle(frame)
            frame = self.draw_court(frame)
            outputs.append(frame)
        return outputs

    def draw_background_rectangle(self, frame):
        #draw rectangle
        cv2.rectangle(frame, (self.start_x, self.start_y), (self.end_x, self.end_y), (66, 66, 66), cv2.FILLED)
        return frame

    def draw_court(self, frame):
        for i in range(0, len(self.drawing_keypoints), 2):
            x = int(self.drawing_keypoints[i])
            y = int(self.drawing_keypoints[i+1])
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)

        #draw lines
        for line in self.lines:
            x1 = int(self.drawing_keypoints[line[0]*2])
            y1 = int(self.drawing_keypoints[line[0]*2 + 1])
            x2 = int(self.drawing_keypoints[line[1]*2])
            y2 = int(self.drawing_keypoints[line[1]*2 + 1])
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)    

        #draw net
        x1 = int(self.drawing_keypoints[0])
        y1 = int((self.drawing_keypoints[1] + self.drawing_keypoints[5]) / 2)
        x2 = int(self.drawing_keypoints[2])
        y2 = y1
        cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

        return frame

    def draw_point_on_mini_court(self, frames, postions, color=(164, 117, 229)):
        for iter, frame in enumerate(frames):
            for _, position in postions[iter].items():
                x = int(position[0])
                y = int(position[1])
                cv2.circle(frame, (x, y), 5, color, -1)
        return frames