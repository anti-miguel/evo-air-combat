"""Batched six-aircraft simulation, PPO practice and paired exams."""

from .arena import PLANES, Arena
from .exam import paired_exam, round_robin
from .policy import Pilot
from .training import Settings, Trainer

__all__ = ["Arena", "PLANES", "Pilot", "Settings", "Trainer", "paired_exam", "round_robin"]
