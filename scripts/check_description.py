#!/usr/bin/env python3
"""Offline summary of the expanded G1+ description (xacro from pip, no ROS). Prints a markdown report."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import xacro

ROOT = Path(__file__).resolve().parents[1]
TOP = ROOT / "src/humanoid_description/urdf/g1_plus.urdf.xacro"


def summary(args):
    r = ET.fromstring(xacro.process_file(str(TOP), mappings=args).toxml())
    mov = [j for j in r.findall("joint") if j.get("type") == "revolute"]
    mass = sum(float(m.get("value")) for m in r.iter("mass"))
    cols = [c.find("geometry")[0].tag for c in r.iter("collision")]
    rc = r.find("ros2_control")
    world = r.find("joint[@name='world_to_pelvis']")
    return (f"| {' '.join(f'{k}:={v}' for k, v in args.items()) or '(defaults)'} | {len(r.findall('link'))} | {len(mov)} | "
            f"{0 if rc is None else len(rc.findall('joint'))} | {mass:.3f} | "
            f"{', '.join(f'{t} {cols.count(t)}' for t in sorted(set(cols)))} | "
            f"{'z = ' + world.find('origin').get('xyz').split()[2] if world is not None else 'floating'} |")


print("| args | links | revolute | ros2_control joints | mass kg | collisions | base |")
print("|---|---|---|---|---|---|---|")
for a in ({}, {"fixed_base": "false"}, {"lock_legs": "false"}, {"sim": "mock"}, {"ros2_control": "false"}):
    print(summary(a))
up = ET.parse(ROOT / "src/humanoid_description/urdf/upstream/g1_pl.urdf").getroot()
print(f"\nupstream g1_pl.urdf mass: {sum(float(m.get('value')) for m in up.iter('mass')):.3f} kg")
sys.exit(0)
