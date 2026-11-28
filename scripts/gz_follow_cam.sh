#!/usr/bin/env bash
# Gazebo GUI camera: 3/4 front-left view that FOLLOWS the robot (gz CameraTracking services). Run inside the container
# while the GUI is up (live_walk_session.sh starts it). Offset = camera position relative to the robot, m (robot
# faces +x): 2.5 m ahead, 2.5 m to its left, 1.3 m up (~3.8 m away: the whole 1.3 m robot incl. feet in view).
OFF=${CAM_OFFSET:-"x: 2.5, y: 2.5, z: 1.3"}
for i in $(seq 1 90); do gz service -l 2>/dev/null | grep -q '^/gui/follow$' && break; sleep 2; done
sleep 3
gz service -s /gui/follow/offset --reqtype gz.msgs.Vector3d --reptype gz.msgs.Boolean --timeout 3000 --req "$OFF"
gz service -s /gui/follow --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean --timeout 3000 --req 'data: "g1_plus"'
echo "gz_follow_cam: following g1_plus, offset {$OFF}"
