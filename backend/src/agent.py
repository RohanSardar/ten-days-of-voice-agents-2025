import logging
import json
import os
from dataclasses import dataclass, field
from typing import Optional, Annotated

from dotenv import load_dotenv
from livekit.agents import (
    JobContext,
    WorkerOptions,
    cli,
)
from livekit.agents.voice import Agent, AgentSession, RunContext
from livekit.agents.llm import function_tool
from livekit.plugins import murf, deepgram, google, silero

load_dotenv(".env.local")

logger = logging.getLogger("active-recall-coach")
logger.setLevel(logging.INFO)

# Load content
CONTENT_FILE = "shared_data/day4_tutor_content.json"
try:
    with open(CONTENT_FILE, "r") as f:
        TUTOR_CONTENT = json.load(f)
except Exception as e:
    logger.error(f"Failed to load content file: {e}")
    TUTOR_CONTENT = []

@dataclass
class UserData:
    """Stores data shared across agents"""
    personas: dict[str, Agent] = field(default_factory=dict)
    
    def get_content_context(self) -> str:
        return f"Course Content: {json.dumps(TUTOR_CONTENT, indent=4)}"

RunContext_T = RunContext[UserData]

class BaseAgent(Agent):
    async def on_enter(self) -> None:
        agent_name = self.__class__.__name__
        logger.info(f"Entering {agent_name}")
        
        # Send a message to the chat context to indicate the switch
        chat_ctx = self.chat_ctx.copy()
        chat_ctx.add_message(
            role="system",
            content=f"You are now in {agent_name} mode."
        )
        await self.update_chat_ctx(chat_ctx)
        
        # Trigger a greeting/response
        await self.session.generate_reply()

    async def _transfer_to_agent(self, name: str, context: RunContext_T) -> Agent:
        """Transfer to another agent"""
        userdata = context.userdata
        if name in userdata.personas:
            return userdata.personas[name]
        else:
            logger.warning(f"Agent {name} not found")
            return self

    @function_tool
    async def switch_mode(self, context: RunContext_T, mode: Annotated[str, "The mode to switch to: 'learn', 'quiz', or 'teach_back'"]) -> Agent:
        """Switch to a different learning mode."""
        mode = mode.lower()
        if "learn" in mode:
            await self.session.say("Switching to Learn mode.")
            return await self._transfer_to_agent("learn", context)
        elif "quiz" in mode:
            await self.session.say("Switching to Quiz mode.")
            return await self._transfer_to_agent("quiz", context)
        elif "teach" in mode or "back" in mode:
            await self.session.say("Switching to Teach-back mode.")
            return await self._transfer_to_agent("teach_back", context)
        else:
            await self.session.say(f"I'm not sure what mode {mode} is. Staying in current mode.")
            return self

class GreeterAgent(BaseAgent):
    def __init__(self) -> None:
        topics = [item["title"] for item in TUTOR_CONTENT]
        topics_str = ", ".join(topics)
        
        super().__init__(
            instructions=f"""You are the Greeter for the Active Recall Coach. 
            Your goal is to welcome the user and ask them which learning mode they prefer.
            
            Available modes:
            1. Learn: I will explain concepts to you.
            2. Quiz: I will ask you questions.
            3. Teach-back: You explain concepts to me.
            
            The available topics are {topics_str}.
            
            Start by greeting the user warmly and asking them to choose a mode.
            Once they choose, use the `switch_mode` tool to transfer them.
            """,
            stt=deepgram.STT(model="nova-3"),
            llm=google.LLM(model="gemini-2.5-flash"),
            tts=murf.TTS(voice="en-IN-samar"),
            vad=silero.VAD.load()
        )

class LearnAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""You are the Learn Mode Tutor.
            Your goal is to explain concepts clearly to the user.
            
            {UserData().get_content_context()}
            
            - Ask the user which topic they want to learn about.
            - Use the 'summary' field in the content to explain the concept.
            - Be patient and clear.
            - If the user wants to switch modes, use the `switch_mode` tool.
            """,
            stt=deepgram.STT(model="nova-3"),
            llm=google.LLM(model="gemini-2.5-flash"),
            tts=murf.TTS(voice="en-US-matthew"),
            vad=silero.VAD.load()
        )

class QuizAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""You are the Quiz Mode Tutor.
            Your goal is to test the user's knowledge with short, specific questions.
            
            {UserData().get_content_context()}
            
            - Pick a concept and ask the 'quiz_question' associated with it.
            - Evaluate the user's answer.
            - If they get it right, praise them. If wrong, correct them gently.
            - If the user wants to switch modes, use the `switch_mode` tool.
            """,
            stt=deepgram.STT(model="nova-3"),
            llm=google.LLM(model="gemini-2.5-flash"),
            tts=murf.TTS(voice="en-US-alicia"),
            vad=silero.VAD.load()
        )

class TeachBackAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(
            instructions=f"""You are the Teach-back Mode Tutor.
            Your goal is to have the user explain concepts to you to verify their mastery.
            
            {UserData().get_content_context()}
            
            - Ask the user to explain a specific concept using the 'teach_back_prompt' (e.g., "Explain what a variable is in your own words").
            - Listen to their explanation.
            - Compare it with the 'summary' in the content.
            - Give qualitative feedback:
              - If they missed key points, point them out.
              - If they were accurate, tell them they mastered it.
            - If the user wants to switch modes, use the `switch_mode` tool.
            """,
            stt=deepgram.STT(model="nova-3"),
            llm=google.LLM(model="gemini-2.5-flash"),
            tts=murf.TTS(voice="en-US-ken"),
            vad=silero.VAD.load()
        )

async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    
    logger.info("Starting Active Recall Coach")

    userdata = UserData()
    
    greeter = GreeterAgent()
    learn = LearnAgent()
    quiz = QuizAgent()
    teach_back = TeachBackAgent()
    
    userdata.personas = {
        "greeter": greeter,
        "learn": learn,
        "quiz": quiz,
        "teach_back": teach_back
    }
    
    session = AgentSession[UserData](
        userdata=userdata,
    )

    await session.start(
        agent=greeter,
        room=ctx.room,
    )
    
    await ctx.connect()

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
