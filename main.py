from agents import Agent, OpenAIChatCompletionsModel, Runner, set_tracing_disabled, function_tool
from openai import AsyncOpenAI
from decouple import config 
import asyncio

set_tracing_disabled(True)

gemini_api_key = config("GEMINI_API_KEY")
gemini_base_url = config("GEMINI_BASE_URL")
gemini_model_name = config("GEMINI_MODEL_NAME")

gemini_client = AsyncOpenAI(api_key=str(gemini_api_key), base_url=str(gemini_base_url))                        
gemini_model = OpenAIChatCompletionsModel(openai_client=gemini_client, model=str(gemini_model_name))

@function_tool

async def add (a: int , b: int) -> int:
       """Add two numbers"""
       return a + b


math_agent = Agent(
    name="gemini_agent",
    instructions="You are a helpful assistant that can perform math addition.",
    tools=[add],
    model=gemini_model
)


@function_tool

async def fetch_weather (city: str) -> str:
    """Fetch the weather for a given city"""

    return f"The weather of {city} is very hot, today temperature is 34°C."


weather_assistant = Agent(
    name="weather_agent",
    instructions="You are a weather assistant you can tell weather all around the world.",
    model=gemini_model,
    tools=[fetch_weather]
)

router_agent = Agent(
    name="router_agent",
    instructions="""
    You are a smart router. 
    If the user asks about math → handoff to gemini_agent.
    If the user asks about weather → handoff to weather_agent.
    """,
    model=gemini_model,
    handoffs=[math_agent, weather_assistant]  
)


async def main():
 prompt = input("Enter your prompt: ")
 result = await Runner.run(router_agent, prompt)
 print(result.final_output)


if __name__ == "__main__":
 asyncio.run(main())