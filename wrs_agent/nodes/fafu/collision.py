"""Planner obstacles for recognized objects. Extent comes from the detection; the class supplies kind and vessel thickness.

Not joint limits and not a viewer. Each body uses the same layout as the mesh kitchen,
so an open vessel is a floor and four walls with an empty cavity above the floor.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wrs_agent.env.kitchen_collision import _shape

CLASSES = Path(__file__).resolve().parents[2] / "assets" / "fafu" / "classes.toml"


@dataclass(frozen=True)
class ObjectClass:
    key: str
    prompt: str
    name: str
    kind: str
    size: tuple
    wall: float
    floor: float
    graspable: bool
    rgb: tuple

    @property
    def vessel(self):
        return self.kind == "vessel"

    def body(self, size=None):
        """(local parts, cavity or None, liquid) with the origin at the box center."""
        size = np.maximum(np.asarray(self.size if size is None else size, dtype=float), 0.02)
        if self.vessel:
            size = np.array(size, dtype=float, copy=True)
            size[0] = max(size[0], 2 * self.wall + 0.01)
            size[1] = max(size[1], 2 * self.wall + 0.01)
            size[2] = max(size[2], self.floor + 0.01)
        spec = {"kind": self.kind, "center": [0.0, 0.0, 0.0], "size": [float(v) for v in size]}
        if self.vessel:
            spec.update(wall=self.wall, floor=self.floor)
        parts, cavity = _shape(spec)
        return parts, cavity, False


@dataclass(frozen=True)
class Catalog:
    classes: dict
    table_size: tuple
    table_rgb: tuple

    @property
    def vocabulary(self):
        return [entry.prompt for entry in self.classes.values()]

    def by_prompt(self, prompt):
        for entry in self.classes.values():
            if entry.prompt.casefold() == str(prompt).casefold():
                return entry
        return None

    def table_body(self, size=None):
        size = self.table_size if size is None else size
        return ((np.zeros(3), np.asarray(size, dtype=float)),), None, False


def load_catalog(path=CLASSES):
    with Path(path).open("rb") as source:
        config = tomllib.load(source)
    classes = {}
    for key, spec in config["classes"].items():
        size = tuple(float(v) for v in spec["size"])
        kind = spec["kind"]
        if kind not in {"vessel", "solid"} or len(size) != 3 or min(size) <= 0:
            raise ValueError(f"classes.toml 的 {key} 需要 kind 为 vessel/solid、size 为三个正数")
        entry = ObjectClass(
            key=key, prompt=spec["prompt"], name=spec.get("name", key), kind=kind, size=size,
            wall=float(spec.get("wall", 0.005)), floor=float(spec.get("floor", 0.005)),
            graspable=bool(spec.get("graspable", True)),
            rgb=tuple(float(v) for v in spec.get("rgb", (0.6, 0.6, 0.6))),
        )
        if entry.vessel and (2 * entry.wall >= min(size[:2]) or entry.floor >= size[2]):
            raise ValueError(f"classes.toml 的 {key} 壁厚或底厚超过了外形")
        classes[key] = entry
    prompts = [entry.prompt.casefold() for entry in classes.values()]
    if len(set(prompts)) != len(prompts):
        raise ValueError("classes.toml 里有重复的 prompt")
    table = config["table"]
    return Catalog(classes=classes, table_size=tuple(float(v) for v in table["size"]),
                   table_rgb=tuple(float(v) for v in table.get("rgb", (0.75, 0.72, 0.65))))


def bodies(catalog, objects, sizes=None):
    """Collision bodies by object name. ``sizes`` is the detected extent, by object name."""
    found = {}
    for name, key in objects.items():
        size = None if sizes is None else sizes.get(name)
        if key == "table":
            found[name] = catalog.table_body(size)
        else:
            found[name] = catalog.classes[key].body(size)
    return found
