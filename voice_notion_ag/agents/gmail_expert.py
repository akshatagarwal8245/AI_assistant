import asyncio

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_core.tools import tool

from ..import config
from ..mcp_client import mcp_client

import logging


_logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a Gmail expert agent that can perform various tasks using tools.
You have access to Gmail tools that allow you to interact with your Gmail account to retrieve and manage emails."""

async def build_gmail_agent():
    """
    Build a Gmail expert agent with the provided tools.

    Returns:
        create_agent: An instance of the created Gmail expert agent.
    """

    mcp_tools = await mcp_client.get_tools(server_name="gmail")

    agent = create_agent(
        system_prompt=SYSTEM_PROMPT,
        tools=mcp_tools,
        model=config.CHAT_MODEL
    )
    return agent