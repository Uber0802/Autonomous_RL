"""Single source of truth for the CRONOS version string.

`main.py::_dump_run_config` stamps this into every run's `run_config.json`, so
it says which code produced a set of results. Bump it in the same commit that
moves the git tag; nothing derives it automatically.

Dependency-free, so the offline plot tools can import it without a GPU stack.
"""

__version__ = "V1.0"

# Config-file format version. The `cronos_version` key inside a config is an
# annotation only: `envs/config.py` accepts it but does not validate it.
CONFIG_FORMAT_VERSION = "V1.0"
