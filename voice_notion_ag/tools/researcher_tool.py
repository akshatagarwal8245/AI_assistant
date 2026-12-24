from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from .. import config
import logging

_logger = logging.getLogger(__name__)

_llm = ChatOpenAI(model_name=config.CHAT_MODEL, temperature=0.3)
_tavily = TavilySearch(api_key=config.TAVILY_API_KEY, max_results=5)

@tool
def research(topic: str) -> str:
    """
    Research a topic using TavilySearch.

    Args:
        topic (str): The topic to research.

    Returns:
        str: A summary of the research results.
    """
    _logger.info(f"Researching topic: {topic}")
    search_results_raw = _tavily.invoke(topic)

    results_text = "\n".join([result["content"] for result in search_results_raw["results"]])
    _logger.info(f"Raw search results: {results_text}")

    PROMPT = f"""
    You are a research assistant. You will be provided with the topic of interest and the search results from TavilySearch.
    Your task is to summarize the information in a concise manner, highlighting the most important points.
    Topic: {topic}
    Search Results:
    {results_text}
    Please provide a summary of the above search results."""

    summary=_llm.invoke(PROMPT)
    return _llm.invoke(PROMPT).content

if __name__ == "__main__":
    print(research.invoke("How smart is gpt-6"))