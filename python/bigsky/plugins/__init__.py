"""Standard plugin discovery and hook registry for Big Sky Python tools.

Plugins are plain objects exposing a ``name`` and any subset of:
  - ``register_cli(subparsers)`` -> dict[command_name, handler(args)]
  - ``pre_analyze(project, rasters, osm)`` -> dict of optional calibration fields
  - ``post_analyze(project, rasters, buildings, photos, profile)`` -> None

Set ``SIERRA_NO_PLUGINS=1`` to run core-only without loading any plugins.
Set ``SIERRA_PLUGINS=pkg.mod1,pkg.mod2`` to load additional plugin modules.
External packages can also publish ``bigsky.plugins`` entry points.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os


def plugins_disabled() -> bool:
    return os.environ.get("SIERRA_NO_PLUGINS", "").strip().lower() in ("1", "true", "yes")


def _extract(module):
    plugin = getattr(module, "PLUGIN", None)
    if plugin is not None:
        return plugin
    factory = getattr(module, "get_plugin", None)
    if callable(factory):
        return factory()
    return None


def load_plugins() -> list:
    if plugins_disabled():
        return []
    loaded = []
    seen = set()

    def add(plugin):
        if plugin is None:
            return
        name = getattr(plugin, "name", None) or type(plugin).__name__
        if name not in seen:
            seen.add(name)
            loaded.append(plugin)

    # Built-in unified science plugin.
    try:
        add(_extract(importlib.import_module("bigsky.plugins.science")))
    except Exception:
        pass

    # Explicit extra modules via SIERRA_PLUGINS.
    extra = os.environ.get("SIERRA_PLUGINS", "").strip()
    if extra:
        for spec in extra.split(","):
            spec = spec.strip()
            if spec:
                add(_extract(importlib.import_module(spec)))

    # Standard installed package entry points.
    try:
        eps = importlib.metadata.entry_points(group="bigsky.plugins")
        for ep in eps:
            obj = ep.load()
            add(obj() if callable(obj) else obj)
    except Exception:
        pass

    return loaded


def register_cli(commands) -> dict:
    handlers = {}
    for plugin in load_plugins():
        hook = getattr(plugin, "register_cli", None)
        if callable(hook):
            extra = hook(commands) or {}
            handlers.update(extra)
    return handlers


def run_pre_analyze(project, rasters, osm) -> dict:
    merged = {}
    for plugin in load_plugins():
        hook = getattr(plugin, "pre_analyze", None)
        if callable(hook):
            result = hook(project, rasters, osm)
            if result:
                merged.update(result)
    return merged


def run_post_analyze(project, rasters, buildings, photos, profile) -> None:
    for plugin in load_plugins():
        hook = getattr(plugin, "post_analyze", None)
        if callable(hook):
            hook(project, rasters, buildings, photos, profile)
