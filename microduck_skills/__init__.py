from __future__ import annotations

import importlib
import inspect
from pathlib import Path

# constants

SKIP_MODULES = {'__init__', 'court'}

# discovery

def discover_tasks() -> dict[str, type]:
    """Auto-discover every `Task` subclass with a `name` attribute in `microduck_skills/`."""
    from train_microduck_skill import Task

    tasks: dict[str, type] = {}
    for path in sorted(Path(__file__).parent.glob('*.py')):
        if path.stem in SKIP_MODULES or path.stem.startswith('_'):
            continue

        module = importlib.import_module(f'{__name__}.{path.stem}')
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and issubclass(cls, Task) and getattr(cls, 'name', ''):
                tasks[cls.name] = cls

    return tasks

class TaskRegistry(dict):
    """Lazy dict auto-discovering skills on first read (avoids circular imports)."""

    def __init__(self):
        super().__init__()
        self._loaded = False

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        self.update(discover_tasks())

    def __getitem__(self, key):
        self._load()
        return super().__getitem__(key)

    def __contains__(self, key):
        self._load()
        return super().__contains__(key)

    def __iter__(self):
        self._load()
        return super().__iter__()

    def __len__(self):
        self._load()
        return super().__len__()

    def __bool__(self):
        self._load()
        return bool(super().__len__())

    def __repr__(self):
        self._load()
        return super().__repr__()

    def get(self, key, default_val = None):
        self._load()
        return super().get(key, default_val)

    def keys(self):
        self._load()
        return super().keys()

    def values(self):
        self._load()
        return super().values()

    def items(self):
        self._load()
        return super().items()
