"""Main module for core functionality."""

from effortsharing.pathways.global_pathways import add_country_groups, merge_data
from effortsharing.save import load_rci as _load_rci
from effortsharing.save import save_rbw, save_regions, save_total


def load_rci(config, xr_data=None):
    """Load responsibility capability index (RCI) data from netcdf file.
    
    Args:
        config: Configuration object
        xr_data: Optional xarray Dataset containing region dimension.
    
    Returns:
        xarray Dataset with RCI data
    """
    if xr_data is not None:
        return _load_rci(config, region_dim=xr_data.Region)
    else:
        return _load_rci(config, region_dim=None)


__all__ = [
    "merge_data",
    "add_country_groups",
    "save_regions",
    "save_total",
    "save_rbw",
    "load_rci",
]



