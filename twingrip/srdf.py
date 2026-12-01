"""Read the SRDF MoveIt Pro loads."""
import xml.etree.ElementTree as ET

from . import paths


def disabled_collisions(path=paths.SRDF) -> dict:
    """{frozenset(link, link): reason} for every pair the planner ignores."""
    return {
        frozenset((el.get("link1"), el.get("link2"))): el.get("reason")
        for el in ET.parse(path).getroot().findall("disable_collisions")
    }


def group_state(name: str, path=paths.SRDF) -> dict:
    """{joint: value} of a named state."""
    root = ET.parse(path).getroot()
    state = next(el for el in root.findall("group_state") if el.get("name") == name)
    return {j.get("name"): float(j.get("value")) for j in state.findall("joint")}
