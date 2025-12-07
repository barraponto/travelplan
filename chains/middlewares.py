from typing import Any, override

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware.types import AgentMiddleware
from langgraph.runtime import Runtime
from pydantic import BaseModel

from settings import Settings


class CityResponse(BaseModel):
    city: str
    country: str


class PlacesResponse(BaseModel):
    places: list[str]


class TripStateExtractorMiddleware(AgentMiddleware):
    def __init__(self, settings: Settings):
        self.city_extractor_agent = create_agent(
            model=settings.groq_base_model,
            response_format=CityResponse,
            system_prompt="You are a helpful assistant that extracts a city name and country from the user's input. Do not use tools.",
            tools=[],
        )

        self.places_extractor_agent = create_agent(
            model=settings.groq_advanced_model,
            response_format=PlacesResponse,
            system_prompt="You are a helpful assistant that extracts a list of touristical places of interest from the user's input. Do not use tools.",
            tools=[],
        )

    @override
    def before_model(
        self, state: AgentState[str], runtime: Runtime[None]
    ) -> dict[str, Any] | None:
        messages = state.get("messages", [])

        if not messages:
            return dict(**state)

        if not state.get("city"):
            response = self.city_extractor_agent.invoke({"messages": messages[-1:]})
            structured_response: CityResponse | None = response.get(
                "structured_response"
            )

            if not structured_response:
                return dict(**state)

            return {
                **state,
                "city": structured_response.city,
                "country": structured_response.country,
            }

        if not state.get("places"):
            response = self.places_extractor_agent.invoke({"messages": messages[-2:]})
            structured_response: PlacesResponse | None = response.get(
                "structured_response"
            )

            if not structured_response:
                return dict(**state)

            return {
                **state,
                "places": structured_response.places,
            }

        return dict(**state)
