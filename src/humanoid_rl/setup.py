from setuptools import find_packages, setup

package_name = "humanoid_rl"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/eval", ["eval/eval_commands.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="RL phase 2 prep (flag rl_balance_policy)",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["stage2_policy_node = humanoid_rl.live.stage2_policy_node:main",
                                     "mujoco_sim_node = humanoid_rl.live.mujoco_sim_node:main"]},
)
