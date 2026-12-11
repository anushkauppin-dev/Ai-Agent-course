
import asyncio
import os

import chainlit as cl
import dotenv

# Load .env before importing nutrition_agent, which reads EXA_API_KEY at import time
dotenv.load_dotenv()

from agents import (
    InputGuardrailTripwireTriggered,
    MaxTurnsExceeded,
    Runner,
    SQLiteSession,
)

from nutrition_agent import (
    exa_search_mcp,
    breakfast_advisor_guarded,
)

from openai.types.responses import ResponseTextDeltaEvent


# The Exa MCP server object is shared by every user, so connect it
# once for the whole app instead of once per new chat. Reconnecting
# it on every chat could break another user's search mid-request.
_exa_lock = asyncio.Lock()
_exa_connected = False

# Planner, allergy check, calories, prices, allergy re-check and the
# final answer take more than the SDK's default of 10 turns.
MAX_TURNS = 20


async def ensure_exa_connected():
    global _exa_connected
    async with _exa_lock:
        if not _exa_connected:
            await exa_search_mcp.connect()
            _exa_connected = True


async def reset_exa_connection():
    global _exa_connected
    async with _exa_lock:
        try:
            await exa_search_mcp.cleanup()
        except Exception:
            pass
        _exa_connected = False


# Start chatbot session
@cl.on_chat_start
async def on_chat_start():

    # One history per chat; ":memory:" keeps it out of shared files.
    session = SQLiteSession(cl.context.session.id)

    cl.user_session.set("agent_session", session)

    try:
        await ensure_exa_connected()
    except Exception as e:
        print(f"Exa MCP connection failed: {e!r}")


# Handle user messages
@cl.on_message
async def on_message(message: cl.Message):

    session = cl.user_session.get("agent_session")

    msg = cl.Message(content="")

    try:

        # Reconnect if the first attempt failed or a past error reset it
        await ensure_exa_connected()

        # Run the Multi-Agent Breakfast Advisor
        result = Runner.run_streamed(
            breakfast_advisor_guarded,
            message.content,
            session=session,
            max_turns=MAX_TURNS,
        )

        async for event in result.stream_events():

            # Stream final response token by token
            if (
                event.type == "raw_response_event"
                and isinstance(event.data, ResponseTextDeltaEvent)
            ):

                await msg.stream_token(token=event.data.delta)

                print(event.data.delta, end="", flush=True)

            # Display tool calls in Chainlit
            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):

                with cl.Step(
                    name=event.data.item.name,
                    type="tool"
                ) as step:

                    step.input = event.data.item.arguments

                    print(
                        f"\nTool call: {event.data.item.name} "
                        f"with args: {event.data.item.arguments}"
                    )

        await msg.update()

    except InputGuardrailTripwireTriggered:

        await cl.Message(
            content="Sorry! I can only answer food-related questions."
        ).send()

    except MaxTurnsExceeded:

        await cl.Message(
            content=(
                "That request needed too many steps. "
                "Try asking for fewer meals, or a simpler request."
            )
        ).send()

    except Exception as e:

        # Anything else (Exa timeout, OpenAI rate limit, network
        # error): tell the user instead of leaving a blank message.
        print(f"\nRun failed: {e!r}")
        await reset_exa_connection()
        await cl.Message(
            content=(
                "Sorry, something went wrong while preparing your "
                "breakfast plan (a search or model service may be "
                "busy). Please try again in a moment."
            )
        ).send()


# Authentication
@cl.password_auth_callback
def auth_callback(username: str, password: str):

    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):

        return cl.User(
            identifier="Student",
            metadata={
                "role": "student",
                "provider": "credentials",
            },
        )

    return None
