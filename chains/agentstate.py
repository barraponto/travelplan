from typing import NotRequired

from langchain.agents import AgentState


class TripState(AgentState[str]):
    city: NotRequired[str]
    country: NotRequired[str]
    places: NotRequired[list[str]]
