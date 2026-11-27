#!/bin/bash
# Source ROS 2 and (if built) the workspace overlay, then run the given command.
set -e
# Isolate gz-transport per container (two Gazebo instances would otherwise share /clock).
export GZ_PARTITION="${GZ_PARTITION:-$(hostname)}"
source /opt/ros/jazzy/setup.bash
if [ -f "$HOME/humanoid/install/setup.bash" ]; then
  source "$HOME/humanoid/install/setup.bash"
fi
exec "$@"
