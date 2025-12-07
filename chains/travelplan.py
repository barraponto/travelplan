from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage

from chains.agentstate import TripState
from chains.dynamic_prompt import phase_aware_prompt
from chains.middlewares import TripStateExtractorMiddleware
from settings import Settings


class TravelPlannerChain:
    def __init__(self, settings: Settings):
        self.planer_agent = create_agent(
            model=settings.groq_base_model,
            state_schema=TripState,
            middleware=[
                phase_aware_prompt,
                TripStateExtractorMiddleware(settings),
            ],
        )
        self.state: TripState = {"messages": []}

    def chat(self, message: str) -> AIMessage:
        self.state.get("messages", []).append(HumanMessage(content=message))
        self.state = self.planer_agent.invoke(self.state)
        ai_messages = [
            message
            for message in self.state.get("messages", [])
            if isinstance(message, AIMessage)
        ]
        return ai_messages.pop()
