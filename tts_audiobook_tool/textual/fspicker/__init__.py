"""A library that provides widgets for selecting things from the filesystem."""

######################################################################
# Main app information.
__author__ = "Dave Pearson"
__copyright__ = "Copyright 2023-2025, Dave Pearson"
__credits__ = ["Dave Pearson"]
__maintainer__ = "Dave Pearson"
__email__ = "davep@davep.org"
__version__ = "1.0.1"  # vendored: no installed package metadata to query
__licence__ = "MIT"

##############################################################################
# Local imports.
from .icons import Icons
from .path_filters import Filter, Filters
from .path_maker import MakePath
from .pick_spec import Existence, Kind, PickSpec, Validator
from .picker_screen import PickerScreen

##############################################################################
# Export the imports.
__all__ = [
    "Existence",
    "Filter",
    "Filters",
    "Icons",
    "Kind",
    "MakePath",
    "PickSpec",
    "PickerScreen",
    "Validator",
]

### __init__.py ends here
