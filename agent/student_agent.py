"""Competition entry point: shared policy, per-request routing and a per-game help budget."""

from .hints import PublicHelp69
from .strategy import build
from .core import match_choice


class StudentAgent(PublicHelp69, build("arena")):
    choice69 = staticmethod(match_choice)
