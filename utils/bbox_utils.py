def get_center_of_bbox(bbox):
    xmin, ymin, xmax, ymax = bbox
    center_x = int((xmin + xmax) / 2)
    center_y = int((ymin + ymax) / 2)
    return (center_x, center_y)

def measure_distance(point1, point2):
    return ((point1[0] - point2[0])**2 + (point1[1]-point2[1])**2)**0.5

def get_height_of_bbox(bbox):
    return bbox[3] - bbox[1] #ymax - ymin

def measure_xy_distance(point1, point2):
    return abs(point1[0] - point2[0]), abs(point1[1] - point2[1])

def get_mid2points(point1, point2):
    return (point1 + point2)*0.5

def get_closest_keypoint_index(point, keypoints, keypoint_indices):
    closest_distance = float('inf')
    key_point_ind = keypoint_indices[0]
    for keypoint_indix in keypoint_indices:
        keypoint = keypoints[keypoint_indix*2], keypoints[keypoint_indix*2+1]
        distance = abs(point[1]-keypoint[1])

        if distance<closest_distance:
            closest_distance = distance
            key_point_ind = keypoint_indix
    return key_point_ind