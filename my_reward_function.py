import math

def reward_function(params):
    # Extract necessary parameters 변수
    speed = params['speed']
    heading = params['heading']
    waypoints = params['waypoints']
    closest_waypoints = params['closest_waypoints']
    all_wheels_on_track = params['all_wheels_on_track']
    distance_from_center = params['distance_from_center']
    track_width = params['track_width']
    objects_location = params['objects_location']
    agent_x = params['x']
    agent_y = params['y']
    _, next_object_index = params['closest_objects']
    objects_left_of_center = params['objects_left_of_center']
    is_left_of_center = params['is_left_of_center']
    
    # Initialize reward 최소 보상값 
    reward = 1e-3 

    # Calculate track direction 트랙 방향 계산
    next_point = waypoints[closest_waypoints[1]]
    prev_point = waypoints[closest_waypoints[0]]
    track_direction = math.degrees(math.atan2(
        next_point[1] - prev_point[1],
        next_point[0] - prev_point[0]
    ))
    
    # Calculate difference between the track direction and heading 트랙 방향과 해딩 사이의 차이 게산
    direction_diff = abs(track_direction - heading)
    if direction_diff > 180:
        direction_diff = 360 - direction_diff

    # Reward for staying on the track 트랙 위에 유지하는 것에 대한 보상
    if all_wheels_on_track and distance_from_center <= 0.5 * track_width:
        reward = 1.0
    else:
        return float(1e-3)  # Minimum reward if off track or too far from 트랙에서 너무 멀거나 나가면 보상을 최소화한다

    # Penalize for large direction difference (indicating sharp turns) 큰 방향 차이에 대해 불이익을 주다
    if direction_diff > 15:
        reward *= 0.5

    # Speed adjustment: reward higher speed on straights, lower speed on corners 속도 조절: 직선에서 가속, 코너에서 감속 보상
    if direction_diff < 10:  # Straight path
        if speed > 3.0:
            reward += 1.0  # Bonus for maintaining high speed on straights
        else:
            reward *= 0.5  # Penalize for being too slow
    else:  # Cornering
        if speed < 2.0:
            reward += 1.0  # Bonus for reducing speed on corners
        else:
            reward *= 0.5  # Penalize for going too fast in corners

    # Obstacle avoidance 장애물 회피
    if len(objects_location) > 0:
        next_object_loc = objects_location[next_object_index]
        distance_closest_object = math.sqrt(
            (agent_x - next_object_loc[0])**2 + 
            (agent_y - next_object_loc[1])**2
        )
        
        is_same_lane = objects_left_of_center[next_object_index] == is_left_of_center
        if is_same_lane:
            if 0.5 <= distance_closest_object < 0.8:
                reward *= 0.8  # Decrease reward slightly as object gets closer
            elif 0.3 <= distance_closest_object < 0.5:
                reward *= 0.5  # Decrease reward more as object is very close
            elif distance_closest_object < 0.3:
                reward = 1e-3  # Minimum reward for being too close to an object

    return float(reward)
