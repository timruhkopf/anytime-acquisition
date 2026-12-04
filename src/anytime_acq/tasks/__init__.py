"""Pipeline registry: `task.name` in the config selects the function."""

from collections.abc import Callable

from omegaconf import DictConfig

from ..tracking.sink import Run
from .bo import bo
from .toy_regression import toy_regression
from .zso_switching import zso_switching

Pipeline = Callable[[DictConfig, Run], float | None]

TASKS: dict[str, Pipeline] = {
    "bo": bo,
    "toy_regression": toy_regression,
    "zso_switching": zso_switching,  # issue #15
}
