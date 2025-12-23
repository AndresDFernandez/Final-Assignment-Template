# Import necessary libraries
import random
import requests
from smolagents import CodeAgent, InferenceClientModel

# Import our custom tools from their modules
from tools import DuckDuckGoSearchTool, WeatherInfoTool, HubStatsTool
from retriever import GuestInfoRetrieverTool

# Internal helper: detect Ollama models and return a chosen model name (or None)
def _create_client_model(timeout: float = 2.0):
    """
    Internal: query local Ollama endpoint and return the first available model name,
    or None if the endpoint is unreachable or no models are found.
    """
    try:
        resp = requests.get("http://localhost:11434/api/tags", timeout=timeout)
        resp.raise_for_status()
    except requests.exceptions.RequestException:
        print("Ollama endpoint not found, please select a different model provider.")
        return None

    data = resp.json()
    models = [m.get("name") for m in data.get("models", []) if m.get("name")]
    if not models:
        print("No Ollama models available.")
        return None

    print(f"Ollama models: {models}")
    return models[0]

# Initialize the Hugging Face / local Ollama model using internal helper
#model = _create_client_model()
model = InferenceClientModel()
# Initialize the web search tool
search_tool = DuckDuckGoSearchTool()

# Initialize the weather tool
weather_info_tool = WeatherInfoTool()

# Initialize the Hub stats tool
hub_stats_tool = HubStatsTool()

# Load the guest dataset and initialize the guest info tool
#guest_info_tool = GuestInfoRetrieverTool()

# Create Alfred with all the tools
agent = CodeAgent(
    tools=[weather_info_tool, hub_stats_tool, search_tool], 
    model=model,
    add_base_tools=True,  # Add any additional base tools
    planning_interval=3   # Enable planning every 3 steps
)

def run(query: str):
    response = agent.run(query)

    print("Agent's Response:")
    return response