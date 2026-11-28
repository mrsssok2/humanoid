# One camera frame of human landmarks from the Windows capture app (windows/body_cam.py).
# Coordinates are raw MediaPipe axes (x = subject's left / image right, y = down, z = away from camera);
# conversion to robot axes happens only in humanoid_teleop.retarget.landmarks.
std_msgs/Header header          # stamp = ROS receive time, frame_id = "mediapipe_world"
bool valid                      # false = stream stale (watchdog), all arrays may be empty
uint32 session                  # random per sender start
uint32 seq
float64 t_capture               # sender wall clock [s] when the camera frame was read
float64 t_send                  # sender wall clock [s] at send
float32 track_ms                # MediaPipe processing time on the sender
bool mirrored                   # image was flipped before inference (left/right labels swapped)
bool has_pose
geometry_msgs/Point[] pose_world        # 33 MediaPipe Pose world landmarks [m], origin between hips
float32[] pose_visibility               # 33
bool has_left_hand                      # subject's anatomical left
bool has_right_hand
bool hands_world                        # true: metric world landmarks; false: image landmarks in pixels (x*W, y*H, z*W)
geometry_msgs/Point[] left_hand         # 21 MediaPipe Hands landmarks
geometry_msgs/Point[] right_hand        # 21
bool has_anchor                         # image-space body anchor (walking; world landmarks are hip-centred)
float32[] anchor                        # 4: hip_x, hip_y, torso_len [image heights], min visibility (protocol.image_anchor)
