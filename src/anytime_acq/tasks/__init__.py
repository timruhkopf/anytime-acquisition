"""Pipeline registry: `task.name` in the config selects the function."""

from collections.abc import Callable

from omegaconf import DictConfig

from ..tracking.sink import Run
from .bo import bo
from .inverse import inverse
from .toy_regression import toy_regression

Pipeline = Callable[[DictConfig, Run], float | None]

TASKS: dict[str, Pipeline] = {
    "bo": bo,
    "inverse": inverse,  # side direction C: amortized inverse of the frozen PFN (exploratory)
    "toy_regression": toy_regression,  # the template's example; its own tests (`experiment=debug`) use it
}
