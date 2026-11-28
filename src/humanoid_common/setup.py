from setuptools import find_packages, setup

package_name = "humanoid_common"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/foot_lock.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Pure-Python base shared by every humanoid package",
    license="Apache-2.0",
    tests_require=["pytest"],
)
