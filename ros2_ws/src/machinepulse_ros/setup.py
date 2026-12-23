from glob import glob
from setuptools import find_packages, setup

package_name = "machinepulse_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/worlds", glob("worlds/*.sdf")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PulseTech",
    maintainer_email="a_abbas_ia243@shokan.edu.kz",
    description="Simulation-only MachinePulse electric drive ROS integration",
    license="MIT",
    entry_points={"console_scripts": ["drive_node = machinepulse_ros.drive_node:main"]},
)
