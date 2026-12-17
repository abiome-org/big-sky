"""Verify the shipped plant and material catalogs and knowledge CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "knowledge"
sys.path.insert(0, str(ROOT / "python"))

from bigsky.knowledge import KnowledgeIndex, find_knowledge


def test_catalog_load_and_query():
    index = KnowledgeIndex(DATA)
    assert len(index.species) >= 45
    assert {s["growth_habit"] for s in index.species} >= {"tree", "shrub", "grass"}
    assert len(index.materials) >= 35

    pine = index.show("pinus_ponderosa")
    assert pine["scientific_name"] == "Pinus ponderosa"
    assert "provenance" not in pine
    assert "coverage_summary" not in index.plants

    with pytest.raises(KeyError):
        index.show("nonexistent_species")

    co_trees = index.query(region="CO", habit="tree")
    assert any(s["species_id"] == "pinus_ponderosa" for s in co_trees)
    assert all(s["growth_habit"] == "tree" for s in co_trees)


def test_physical_invariants():
    index = KnowledgeIndex(DATA)
    bands = [400, 440, 480, 520, 560, 600, 640, 680, 720, 780, 850, 950]
    for plant in index.species:
        h = plant["allometry"]
        assert 0 < h["height_min_m"] <= h["height_typical_m"] <= h["height_max_m"]
        assert h["dbh_to_height_a"] > 0 and 0 < h["dbh_to_height_b"] < 2
        assert 0 < h["crown_radius_to_height"] < 1
        s = plant["spectra"]
        assert s["wavelengths_nm"] == bands
        live = s["foliage_live_reflectance"]
        trans = s["foliage_live_transmittance"]
        assert len(live) == len(trans) == 12
        assert all(0 <= r + t < 1 for r, t in zip(live, trans, strict=True))
        assert live[10] > 2 * max(live[4], live[7])

    for m in index.materials:
        assert "provenance" not in m
        assert len(m["reflectance"]) == len(m["transmittance"]) == 12
        assert all(r >= 0 and t >= 0 and r + t < 1 for r, t in zip(m["reflectance"], m["transmittance"], strict=True))


def test_discovery_and_cli(monkeypatch):
    monkeypatch.setenv("SIERRA_KNOWLEDGE_DIR", str(DATA))
    assert find_knowledge() == DATA.resolve()
    env = os.environ | {"PYTHONPATH": str(ROOT / "python"), "SIERRA_KNOWLEDGE_DIR": str(DATA)}
    out = subprocess.check_output([sys.executable, "-m", "bigsky.knowledge", "list"], env=env, text=True)
    listed = json.loads(out)
    assert len(listed) == len(KnowledgeIndex(DATA).species)
