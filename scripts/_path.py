"""Put src/ on sys.path so scripts run with the shared interpreter without installing the package.

Usage, first line of every script in this directory:  `import _path  # noqa: F401`
"""
import pathlib
import sys

_SRC = str(pathlib.Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
