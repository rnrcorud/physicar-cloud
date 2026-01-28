import math

def reward_function(params):
    # -----------------------
    # 1) Read params
    # -----------------------
    speed = params.get('speed', 0.0)
    heading = params.get('heading', 0.0)
    steering = abs(params.get('steering_angle', 0.0))

    waypoints = params.get('waypoints', [])
    closest_waypoints = params.get('closest_waypoints', [0, 1])

    all_wheels_on_track = params.get('all_wheels_on_track', True)
    distance_from_center = params.get('distance_from_center', 0.0)
    track_width = params.get('track_width', 1.0)

    objects_location = params.get('objects_location', [])
    agent_x = params.get('x', 0.0)
    agent_y = params.get('y', 0.0)
    closest_objects = params.get('closest_objects', (0, 0))
    _, next_object_index = closest_objects

    objects_left_of_center = params.get('objects_left_of_center', [])
    is_left_of_center = params.get('is_left_of_center', True)

    # -----------------------
    # 2) Initialize reward
    # -----------------------
    reward = 1e-3

    # -----------------------
    # 3) Hard fail: off-track or too far
    # -----------------------
    if (not all_wheels_on_track) or (distance_from_center > 0.5 * track_width):
        return float(1e-3)

    # -----------------------
    # 4) Centerline reward
    # -----------------------
    marker_1 = 0.10 * track_width
    marker_2 = 0.25 * track_width
    marker_3 = 0.50 * track_width

    if distance_from_center <= marker_1:
        reward = 1.0
    elif distance_from_center <= marker_2:
        reward = 0.8
    elif distance_from_center <= marker_3:
        reward = 0.5
    else:
        reward = 1e-3

    # -----------------------
    # 5) Track direction & heading alignment
    # -----------------------
    direction_diff = 0.0
    if waypoints and len(waypoints) > 1:
        next_point = waypoints[closest_waypoints[1]]
        prev_point = waypoints[closest_waypoints[0]]
        track_direction = math.degrees(math.atan2(
            next_point[1] - prev_point[1],
            next_point[0] - prev_point[0]
        ))

        direction_diff = abs(track_direction - heading)
        if direction_diff > 180:
            direction_diff = 360 - direction_diff

    if direction_diff > 15:
        reward *= 0.6

    # -----------------------
    # 6) Steering penalty (zig-zag mitigation)
    # -----------------------
    ABS_STEERING_THRESHOLD = 15.0
    if steering > ABS_STEERING_THRESHOLD:
        reward *= 0.8

    # -----------------------
    # 7) Speed shaping (Action Space max 1.5 m/s)
    # -----------------------
    if direction_diff < 10:  # straight-ish
        if speed >= 1.4:
            reward += 1.0
        elif speed < 1.0:
            reward *= 0.7
    else:  # corner-ish
        if speed <= 1.0:
            reward += 0.6
        elif speed > 1.4:
            reward *= 0.7

    # -----------------------
    # 8) Obstacle avoidance + "recovery" behavior (NO reverse, but slow+align)
    # -----------------------
    danger = False  # 위험상태 플래그
    danger_level = 0.0

    # (A) Off-track 임박 위험도: 바깥쪽(0.5*W)에 가까울수록 위험
    edge_ratio = distance_from_center / (0.5 * track_width)  # 0~1
    if edge_ratio > 0.85:  # 85% 이상이면 "이탈 임박"
        danger = True
        danger_level = max(danger_level, edge_ratio)

    # (B) 장애물 위험도(같은 차선 + 가까움)
    if objects_location and 0 <= next_object_index < len(objects_location):
        obj_x, obj_y = objects_location[next_object_index]
        dist_obj = math.sqrt((agent_x - obj_x)**2 + (agent_y - obj_y)**2)

        if objects_left_of_center and next_object_index < len(objects_left_of_center):
            is_same_lane = (objects_left_of_center[next_object_index] == is_left_of_center)
        else:
            is_same_lane = False

        if is_same_lane:
            if dist_obj < 0.8:
                danger = True
                # 가까울수록 위험도↑ (0.3이면 매우 위험)
                danger_level = max(danger_level, min(1.0, (0.8 - dist_obj) / 0.5))

            # 기존 감점 로직 유지(조금 완화/강화는 취향)
            if 0.8 <= dist_obj < 1.2:
                reward *= 0.8
            elif 0.5 <= dist_obj < 0.8:
                reward *= 0.6
            elif 0.3 <= dist_obj < 0.5:
                reward *= 0.3
            elif dist_obj < 0.3:
                return 1e-3

    # -----------------------
    # 9) Recovery shaping (핵심)
    # 위험할 때는 "감속 + 방향정렬"을 선택하면 보상
    # -----------------------
    if danger:
        # 위험할수록 고속(1.5) 선택을 더 강하게 벌점
        if speed >= 1.4:
            reward *= (0.5 - 0.2 * min(1.0, danger_level))  # 0.3~0.5 배
        elif speed <= 1.0:
            reward += 0.6 * min(1.0, danger_level)          # 위험할수록 감속 보너스↑

        # 위험할 때는 방향정렬을 더 중요하게
        if direction_diff < 8:
            reward += 0.4 * min(1.0, danger_level)

        # 위험할 때 "과도한 핸들 꺾기"는 오히려 미끄러질 수 있으니 추가 억제
        if steering > 20:
            reward *= 0.7

    return float(reward)
