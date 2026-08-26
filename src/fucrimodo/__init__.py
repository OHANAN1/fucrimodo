from importlib.metadata import version, PackageNotFoundError

# Import version from pyproject.toml
try:
    __version__ = version("fucrimodo")
except PackageNotFoundError:
    __version__ = "unknown"
