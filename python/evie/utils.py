"""
General utilities for TDA-SST Python implementation.

Author: Zach Grey, NIST/ITL/ACMD, zachary.grey@nist.gov
Python port: Claude Code
"""

from pathlib import Path
from typing import Optional


def setup_paths(data_path: Optional[str] = None) -> str:
    """
    Configure data path, defaulting to ``<repo_root>/data``.

    This mirrors the MATLAB ``setup()`` function's path configuration.
    The default is anchored relative to this file via
    ``mfilename('fullpath')``-style resolution so it works from any
    working directory.

    Parameters
    ----------
    data_path : str, optional
        Override path. If provided, returns this path directly.

    Returns
    -------
    data_path : str
        Resolved data directory path.

    Examples
    --------
    >>> DATA_PATH = setup_paths()
    >>> img_file = os.path.join(DATA_PATH, 'sun', 'latest_2048_0193_1218.jpg')
    """
    if data_path is not None:
        return data_path

    # <repo_root>/data  (this file lives at <repo_root>/python/evie/utils.py;
    # three .parent hops climb evie/ -> python/ -> repo_root)
    return str(Path(__file__).resolve().parent.parent.parent / "data")
