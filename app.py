import streamlit as st
from langchain_core.messages import HumanMessage

from chains.travelplan import TravelPlannerChain
from settings import Settings


@st.cache_resource
def get_settings():
    return Settings()


@st.cache_resource
def get_travel_planner_chain(settings: Settings):
    return TravelPlannerChain(settings)


settings = get_settings()
planner = get_travel_planner_chain(settings)

# Basic session state for chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Streamlit UI
st.title("Agentic Travel Planner")

# Display chat history
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    else:
        with st.chat_message("assistant"):
            st.markdown(message.content)

# Chat input
if prompt := st.chat_input("Let us know your travel plans!"):
    # Add user message
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # Mock AI response (replace with your agent)
    response = planner.chat(prompt)
    with st.chat_message("assistant"):
        st.markdown(response.content)

    # Add assistant message to history
    st.session_state.messages.append(response)
