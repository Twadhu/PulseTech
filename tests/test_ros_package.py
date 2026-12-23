import ast
from pathlib import Path
from xml.etree import ElementTree


def test_ros_package_and_world_are_structurally_valid():
    root = Path(__file__).parents[1] / "ros2_ws" / "src" / "machinepulse_ros"
    package = ElementTree.parse(root / "package.xml").getroot()
    assert package.findtext("name") == "machinepulse_ros"
    world = ElementTree.parse(root / "worlds" / "electric_drive.sdf").getroot()
    joint = world.find("./world/model/joint")
    assert joint is not None and joint.attrib["name"] == "drive_shaft"
    assert joint.findtext("parent") == "stator" and joint.findtext("child") == "rotor"
    for source in (root / "machinepulse_ros" / "drive_node.py", root / "launch" / "drive.launch.py"):
        ast.parse(source.read_text(encoding="utf-8"))
    bridge = (root / "config" / "bridge.yaml").read_text()
    assert "/machinepulse/joint_states" in bridge and "GZ_TO_ROS" in bridge
