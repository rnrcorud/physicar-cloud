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
    # 4) Centerline reward (from 1st code)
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
        reward = 1e-3  # (사실상 위에서 걸러지긴 함)

    # -----------------------
    # 5) Track direction & heading alignment (from 2nd code)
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

    # Direction penalty (너무 틀어짐 방지)
    if direction_diff > 15:
        reward *= 0.6

    # -----------------------
    # 6) Steering penalty (zig-zag mitigation) (from 1st code)
    #    Action space 최대 조향이 25°라면 15°는 적당한 기준
    # -----------------------
    ABS_STEERING_THRESHOLD = 15.0
    if steering > ABS_STEERING_THRESHOLD:
        reward *= 0.8

    # -----------------------
    # 7) Speed shaping (from 2nd code) - Action Space(최대 1.5m/s) 맞춤
    # -----------------------
    # 직선(방향차 작음): 빠르게(1.4~1.5)
    # 코너(방향차 큼): 너무 빠르면 감점, 0.5~1.0 선호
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
    # 8) Obstacle avoidance (from 2nd code)
    # -----------------------
    if objects_location and 0 <= next_object_index < len(objects_location):
        obj_x, obj_y = objects_location[next_object_index]
        distance_closest_object = math.sqrt((agent_x - obj_x)**2 + (agent_y - obj_y)**2)

        # 같은 차선이면 위험으로 판단
        if objects_left_of_center and next_object_index < len(objects_left_of_center):
            is_same_lane = (objects_left_of_center[next_object_index] == is_left_of_center)
        else:
            is_same_lane = False

        if is_same_lane:
            if 0.8 <= distance_closest_object < 1.2:
                reward *= 0.8
            elif 0.5 <= distance_closest_object < 0.8:
                reward *= 0.6
            elif 0.3 <= distance_closest_object < 0.5:
                reward *= 0.3
            elif distance_closest_object < 0.3:
                return 1e-3


    return float(reward)
