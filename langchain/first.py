# step 1 intalize the brain 
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file
model = init_chat_model("gpt-4o-mini")

#step 2 tools 

from langchain_core.tools import Tool, tool
import math


@tool #tool decorator is used to register the function as a tool in the LangChain framework.
def add(reason: str, a: float, b: float) -> float:
    """Add two numbers. In reason, say in one short sentence why you are using this tool."""
    return a + b

@tool
def subtract(reason: str, a: float, b: float) -> float:
    """Subtract two numbers. In reason, say in one short sentence why you are using this tool."""
    return a - b

@tool
def multiply(reason: str, a: float, b: float) -> float:  
    """Multiply two numbers. In reason, say in one short sentence why you are using this tool."""
    return a * b

@tool
def divide(reason: str, a: float, b: float) -> float:
    """Divide two numbers. In reason, say in one short sentence why you are using this tool."""
    if b == 0:
        raise ValueError("Cannot divide by zero.")
    return a / b

@tool 
def square_root(reason: str, a: float) -> float:
    """Calculate the square root of a number. In reason, say in one short sentence why you are using this tool."""
    if a < 0:
        raise ValueError("Cannot calculate the square root of a negative number.")
    return math.sqrt(a)


#step 3 create an agent 

from langchain.agents import create_agent

from langchain.agents.middleware import wrap_model_call

@wrap_model_call
def one_tool_at_a_time(request, handler):
    """Stop the model from requesting several tools at once."""
    settings = {**request.model_settings, "parallel_tool_calls": False}
    return handler(request.override(model_settings=settings))

agent = create_agent(
    model=model,
    tools=[add, subtract, multiply, divide, square_root],
    middleware=[one_tool_at_a_time],
)

# step 4 use the agent to perfrom calculations 
#reason and act framework 
#reason what should i do ? Act  call a math tool 
#observe look at the result and reason again 
#done return the final answer

def run_agent (question: str):
    """run the agent and print each reason, act and observe step."""
    print(f" 😀user: {question}")
    print("-"*50)
    inputs = {"messages": [{"role": "user", "content": question}]}
    # stream gives us every step as soon as it happens
    for step in agent.stream(inputs, stream_mode="updates"):
        for update in step.values():
            for msg in (update or {}).get("messages", []):
                if msg.type == "tool":
                    print(f" 👀 observe: {msg.name} returned {msg.content}")
                elif msg.tool_calls:
                    for call in msg.tool_calls:
                        args = dict(call["args"])
                        print(f" 🧠 reason: {args.pop('reason', '')}")
                        print(f" 🔧 act: {call['name']}({args})")
                else:
                    print(f" 🤖 final answer: {msg.content}")
    print()

# Simple: single tool call
run_agent("What is 42 + 58?")
# Medium: multiple tool calls in sequence
run_agent("What is 15 multiplied by 8, then divided by 3?")
# Complex: the agent must plan a multi-step approach
run_agent (
"I have a rectangle with width 12 and height 7. "
"What is its area, and what is the square root of that area?"
)