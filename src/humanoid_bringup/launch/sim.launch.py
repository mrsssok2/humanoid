"""G1+ upper-body stack: Gazebo Harmonic (fixed pelvis) or mock hardware, controllers, and the app nodes.

    ros2 launch humanoid_bringup sim.launch.py                       # Gazebo, headless, fixed pelvis
    ros2 launch humanoid_bringup sim.launch.py gui:=true rviz:=true
    ros2 launch humanoid_bringup sim.launch.py mock:=true            # no Gazebo: mock_components/GenericSystem
    ros2 launch humanoid_bringup sim.launch.py flags_file:=/path/flags.yaml teleop:=false
    ros2 launch humanoid_bringup sim.launch.py kinematic_walk:=true  # KINEMATIC walking MVP (flag camera_walk_kinematic):
        no world weld, legs locked, zero-gravity world, walk_node + kinematic_base_node set the base pose (no balance)

Data flow: landmark_bridge -> teleop_node -> safety_node -> upper_body_trajectory_controller
           /humanoid/text -> brain_node -> safety_node -> (same controller);  mode_manager decides the source.
Only upper_body_trajectory_controller is active (streaming = single-point trajectories); the position
controller is loaded inactive (both claim the same joints). Written 2026-11-27, NOT run yet.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue



def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    mock = lc("mock") == "true"
    rl = lc("rl_live") == "true"                   # version A: MuJoCo physics, Gazebo display (flag rl_stage2_live)
    kwalk = lc("kinematic_walk") == "true" or rl
    full = kwalk and lc("full_body") == "true"
    legs = kwalk and (lc("leg_animation") == "true" or full or rl)
    fixed_base = "false" if kwalk else lc("fixed_base")
    kw_file = "kinematic_walk_display.sdf" if (rl and lc("rl_display_world") == "true") else "kinematic_walk.sdf"
    world = (os.path.join(get_package_share_directory("humanoid_bringup"), "worlds", kw_file)
             if kwalk else lc("world"))
    sim_time = not mock
    desc = get_package_share_directory("humanoid_description")
    ctl_yaml = os.path.join(get_package_share_directory("humanoid_control"), "config", "controllers.yaml")
    xacro_file = os.path.join(desc, "urdf", "g1_plus.urdf.xacro")
    robot_description = ParameterValue(Command([
        "xacro ", xacro_file,
        " fixed_base:=", fixed_base,
        " lock_legs:=", "false" if legs else ("true" if kwalk else lc("fixed_base")),
        " leg_control:=", "true" if legs else "false",
        " sim:=", "mock" if mock else "gz",
        " controllers_yaml:=", ctl_yaml]), value_type=str)
    acts = []
    if lc("flags_file"):
        acts.append(SetEnvironmentVariable("HUMANOID_FLAGS", lc("flags_file")))
    acts.append(Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
                     parameters=[{"robot_description": robot_description, "use_sim_time": sim_time}]))
    spawners = [
        Node(package="controller_manager", executable="spawner", arguments=["joint_state_broadcaster"], output="screen"),
        Node(package="controller_manager", executable="spawner", arguments=["upper_body_trajectory_controller"], output="screen"),
        Node(package="controller_manager", executable="spawner",
             arguments=["upper_body_position_controller", "--inactive"], output="screen"),
    ]
    if legs:
        spawners.append(Node(package="controller_manager", executable="spawner", arguments=["leg_trajectory_controller"],
                             output="screen"))
    if mock:
        acts.append(Node(package="controller_manager", executable="ros2_control_node", output="screen",
                         parameters=[ctl_yaml], remappings=[("~/robot_description", "/robot_description")]))
        acts += spawners
    else:
        # package://humanoid_description/meshes/... resolves through the share dir's parent
        acts.append(AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", os.path.dirname(desc)))
        gz_args = f"-r -v 3 {world}" if lc("gui") == "true" else f"-r -s -v 3 {world}"
        acts.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items()))
        acts.append(Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                         arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]))
        create = Node(package="ros_gz_sim", executable="create", output="screen",
                      arguments=["-topic", "robot_description", "-name", "g1_plus", "-z", "0.81" if kwalk else "0.0"])     # kinematic: feet ~1 cm above the floor
        acts.append(create)
        acts.append(RegisterEventHandler(OnProcessExit(target_action=create, on_exit=spawners)))
    p = {"use_sim_time": sim_time and not (rl and lc("rl_display_wall_clock") == "true")}   # display nodes off sim time
    acts.append(Node(package="humanoid_control", executable="mode_manager_node", output="screen", parameters=[p]))
    acts.append(Node(package="humanoid_safety", executable="safety_node", output="screen", parameters=[p]))
    if lc("bridge") == "true" and lc("teleop") == "true":
        acts.append(Node(package="humanoid_teleop", executable="landmark_bridge", output="screen",
                         parameters=[{**p, "port": 9871}]))
    if lc("teleop") == "true":
        acts.append(Node(package="humanoid_teleop", executable="teleop_node", output="screen", parameters=[p]))
    if lc("brain") == "true":
        acts.append(Node(package="humanoid_brain", executable="brain_node", output="screen", parameters=[p]))
    if kwalk and not full and not rl:               # full-body v2: the base comes from the feet (teleop), not walk_node
        acts.append(Node(package="humanoid_teleop", executable="walk_node", output="screen", parameters=[p]))
    if kwalk:
        acts.append(Node(package="humanoid_control", executable="kinematic_base_node", output="screen",
                         parameters=[{**p, "gazebo": not mock, "world": "kinematic_walk", "pose_mode": full or rl}]))
    if rl and lc("rl_sim") == "true":          # the RL loop runs on the WALL clock; Gazebo only displays and never paces it (INC-0068)
        # ... and starts only once EVERY controller spawner has exited: pauses fell in the start-up window (INC-0070)
        rl_nodes = [
            Node(package="humanoid_rl", executable="mujoco_sim_node", output="screen",
                 parameters=[{"use_sim_time": False, "model_mjb": lc("rl_model"), "ctrl_dt": 0.02}]),
            Node(package="humanoid_rl", executable="stage2_policy_node", output="screen",
                 parameters=[{"use_sim_time": False, "policy_json": lc("rl_policy"), "defaults_json": lc("rl_defaults")}])]
        exited = set()

        def _after_spawners(event, _context):
            exited.add(event.pid)
            return rl_nodes if len(exited) == len(spawners) else []
        for s in spawners:
            acts.append(RegisterEventHandler(OnProcessExit(target_action=s, on_exit=_after_spawners)))
    if legs and not full and not rl:
        acts.append(Node(package="humanoid_control", executable="gait_node", output="screen", parameters=[p]))
    if lc("rviz") == "true":
        acts.append(Node(package="rviz2", executable="rviz2", output="screen", parameters=[p]))
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="false", description="Gazebo GUI (false = server only, headless)"),
        DeclareLaunchArgument("mock", default_value="false", description="true = mock hardware, no Gazebo"),
        DeclareLaunchArgument("fixed_base", default_value="true", description="weld the pelvis to the world (legs locked)"),
        DeclareLaunchArgument("rviz", default_value="false", description="start RViz"),
        DeclareLaunchArgument("teleop", default_value="true", description="teleop node (needs camera_mode flag)"),
        DeclareLaunchArgument("brain", default_value="true", description="brain node (needs command_mode flag)"),
        DeclareLaunchArgument("bridge", default_value="true", description="UDP landmark bridge on port 9871"),
        DeclareLaunchArgument("flags_file", default_value=os.environ.get("HUMANOID_FLAGS", ""),
                              description="feature flags YAML (default: HUMANOID_FLAGS env)"),
        DeclareLaunchArgument("world", default_value="empty.sdf", description="Gazebo world"),
        DeclareLaunchArgument("full_body", default_value="false",
                              description="with kinematic_walk: KINEMATIC full-body emulator (legs retargeted, base position "
                                          "from the hips, feet-on-floor height; flag camera_full_body)"),
        DeclareLaunchArgument("leg_animation", default_value="false",
                              description="with kinematic_walk: legs in ros2_control + gait_node (KINEMATIC animation; flag walk_leg_animation)"),
        DeclareLaunchArgument("kinematic_walk", default_value="false",
                              description="KINEMATIC walking MVP: unwelded base set by kinematic_base_node (needs camera_walk_kinematic)"),
        DeclareLaunchArgument("rl_live", default_value="false",
                              description="Gazebo integration version A: MuJoCo sim node + stage-2 policy node, Gazebo renders "
                                          "the measured MuJoCo state (needs flag rl_stage2_live + camera_walk_kinematic)"),
        DeclareLaunchArgument("rl_sim", default_value="true",
                              description="false: no MuJoCo sim / policy node (display-only diagnostic: a replayed stream)"),
        DeclareLaunchArgument("rl_display_world", default_value="true",
                              description="rl_live: display-only world (4 ms step, ground without collision)"),
        DeclareLaunchArgument("rl_display_wall_clock", default_value="false",
                              description="rl_live: safety / mode / base nodes on the wall clock instead of Gazebo sim time"),
        DeclareLaunchArgument("rl_model", default_value="rl_runs/live/g1_v4a.mjb", description="scripts/gen_live_sim_model.py output"),
        DeclareLaunchArgument("rl_policy", default_value="", description="stage-2 policy.json (version A)"),
        DeclareLaunchArgument("rl_defaults", default_value="src/humanoid_rl/config/live_defaults_v4a.json",
                              description="scripts/gen_live_defaults.py output"),
        OpaqueFunction(function=_setup),
    ])
