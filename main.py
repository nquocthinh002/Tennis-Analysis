from utils import read_video, save_video
from trackers import PlayerTracker, BallTracker
from court_line_detector import CourtLineDetector
from mini_court import MiniCourt

def main():
    #Read video
    video_frames, fps = read_video('./input_videos/input_video.mp4')
    # print(video_frames[0].shape)
    # print(len(video_frames))

    #Detect Players and Ball
    player_tracker = PlayerTracker(model_path='./yolo26n-seg.pt')
    ball_tracker = BallTracker(model_path='./runs/detect/train/weights/best.pt')

    player_detections = player_tracker.detect_frames(video_frames)
    player_detections = player_tracker.interpolate_player_positions(player_detections)
    ball_detections = ball_tracker.detect_frames(video_frames)
    ball_detections = ball_tracker.interpolate_ball_positions(ball_positions=ball_detections)
    bounce_frames = ball_tracker.detect_bounces(ball_detections)

    # print(len(ball_detections))
    # return 0

    #Court Line Detect
    court_model_path = './checkpoints_tennis_keypoints/best_model.pt'
    court_line_detector = CourtLineDetector(court_model_path)
    court_keypoints = court_line_detector.get_keypoints_on_video(video_frames)
    zones = court_line_detector.get_zones(court_keypoints)

    #Choose players
    player_detections = player_tracker.choose_and_filter_players(court_keypoints, player_detections)

    #Mini court
    mini_court = MiniCourt(video_frames[0])
    #Convert position to mini court positions
    player_mini_court_detections, ball_mini_court_detections = mini_court.convert_bounding_boxes_to_mini_court_coordinates_seg(player_detections, ball_detections, court_keypoints)

    #Draw 
    #Draw court line
    output_video_frames = court_line_detector.draw_zones_on_video(video_frames, zones)
    output_video_frames = court_line_detector.draw_keypoints_on_video(output_video_frames, court_keypoints)

    #Draw player and ball bounding boxes
    output_video_frames = player_tracker.draw_bboxes(output_video_frames, player_detections)
    output_video_frames = ball_tracker.draw_bboxes(output_video_frames, ball_detections)
    output_video_frames = ball_tracker.draw_tennis_effect(output_video_frames, ball_detections)
    # output_video_frames = ball_tracker.draw_bounce_effect(output_video_frames, bounce_frames, zones)
    
    #Draw mini court
    output_video_frames = mini_court.draw_mini_court(output_video_frames)
    output_video_frames = mini_court.draw_point_on_mini_court(output_video_frames, player_mini_court_detections)
    output_video_frames = mini_court.draw_point_on_mini_court(output_video_frames, ball_mini_court_detections, color=(255, 255, 0))
    
    #Save video
    # output_video_path = './output_videos/output_video.avi'
    output_video_path = './output_videos/output_video.mp4'
    save_video(output_video_frames, output_video_path, fps)

if __name__ == '__main__':
    main()