#!/usr/bin/env bash
# Send one text command to the robot's brain during a live session and print the reply:
#   scripts/say.sh "record a move called kick"     (then "done", "play kick", "list moves", "rename kick to big kick", ...)
set -u
docker exec humanoid_live2 bash -c "source /opt/ros/jazzy/setup.bash; source ~/humanoid/install/setup.bash; \
  (timeout 15 ros2 topic echo --once /humanoid/reply std_msgs/msg/String --field data &) ; sleep 1; \
  ros2 topic pub --once /humanoid/text std_msgs/msg/String \"{data: '$1'}\" > /dev/null; wait"
