"""Read the installed plant species and material catalogs."""

import json
import os
import shutil
import sys
from pathlib import Path

BANDS = [400, 440, 480, 520, 560, 600, 640, 680, 720, 780, 850, 950]


def find_knowledge(directory=None) -> Path:
    explicit = directory or os.environ.get("SIERRA_KNOWLEDGE_DIR")
    if explicit:
        return Path(explicit).expanduser().resolve()

    prefixes = [Path(sys.prefix)]
    if prefix := os.environ.get("SIERRA_PREFIX"):
        prefixes.insert(0, Path(prefix))
    if binary := shutil.which("sierra_tile"):
        prefixes.append(Path(binary).resolve().parent.parent)
    candidates = [p / "share/bigsky/knowledge" for p in prefixes]
    candidates += [Path.cwd() / "knowledge", Path(__file__).resolve().parents[3] / "knowledge"]
    for path in candidates:
        if (path / "plants/species_index.json").is_file():
            return path.resolve()
    raise FileNotFoundError("Cannot locate knowledge data. Set SIERRA_KNOWLEDGE_DIR.")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class KnowledgeIndex:
    """Load both indexes once. Query results are the original JSON records."""

    def __init__(self, directory=None):
        self.directory = find_knowledge(directory)
        self.plants = _read(self.directory / "plants/species_index.json")
        self.surfaces = _read(self.directory / "materials/materials_index.json")
        self.species = self.plants["species"]
        self.materials = self.surfaces["materials"]

    def show(self, species_id: str) -> dict:
        for plant in self.species:
            if plant["species_id"] == species_id:
                return plant
        raise KeyError(f"Unknown species {species_id}")

    def query(self, region=None, habit=None) -> list[dict]:
        """Match scenario tags or a two-letter state code."""
        if region:
            region = "_".join(region.casefold().replace("-", " ").split())
        return [
            s
            for s in self.species
            if (not habit or s["growth_habit"].casefold() == habit.casefold())
            and (
                not region
                or region in s["ecology"].get("regions", [])
                or region.upper() in s["ecology"].get("fia_states", [])
            )
        ]
