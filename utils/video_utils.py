import cv2

def read_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return frames, fps

def save_video(output_video_frames, output_video_path, fps):
    # fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    h, w = output_video_frames[0].shape[:2]
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (w, h))

    for frame in output_video_frames:
        writer.write(frame)
    writer.release()