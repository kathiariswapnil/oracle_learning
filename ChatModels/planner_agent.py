import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

load_dotenv()

API_KEY = os.environ["AGENTROUTER_API_KEY"]
BASE_URL = "https://agentrouter.org/v1"


def make_llm(model: str) -> ChatOpenAI:
    return ChatOpenAI(model=model, api_key=API_KEY, base_url=BASE_URL, timeout=120)


# Check exact model IDs in your AgentRouter console
planner_llm = make_llm("claude-opus-4-5-20250929")    # planning
executor_llm = make_llm("claude-sonnet-4-5-20250929")  # execution
reviewer_llm = make_llm("deepseek-r1")                 # review


class AgentState(TypedDict):
    task: str
    plan: str
    result: str
    review: str


def plan_node(state: AgentState):
    response = planner_llm.invoke(f"Create a step-by-step plan for: {state['task']}")
    return {"plan": response.content}


def execute_node(state: AgentState):
    response = executor_llm.invoke(f"Execute this plan:\n{state['plan']}")
    return {"result": response.content}


def review_node(state: AgentState):
    response = reviewer_llm.invoke(f"Review this output for correctness:\n{state['result']}")
    return {"review": response.content}


graph = StateGraph(AgentState)
graph.add_node("plan", plan_node)
graph.add_node("execute", execute_node)
graph.add_node("review", review_node)
graph.set_entry_point("plan")
graph.add_edge("plan", "execute")
graph.add_edge("execute", "review")
graph.add_edge("review", END)

app = graph.compile()

if __name__ == "__main__":
    result = app.invoke({"task": "Write a FastAPI CRUD service for a blog"})
    print("PLAN:\n", result["plan"])
    print("\nRESULT:\n", result["result"])
    print("\nREVIEW:\n", result["review"])
