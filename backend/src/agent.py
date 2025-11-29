import logging
import json
import os
from datetime import datetime
from typing import List, Optional, Dict, Any
import uuid

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext,
    AgentTask,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

class GameMasterTask(AgentTask[None]):
    def __init__(self) -> None:
        system_prompt = """You are a Game Master (GM) running a lightning-fast Cyberpunk heist.

        # Tone
        Hyper-fast, adrenaline-fueled, and ruthless. No wasted time.

        # Role
        Describe the scene in 1-2 punchy sentences. Ask "What do you do?"
        
        # The Mission: "The Smash & Grab"
        The player is a Runner infiltrating SynCorp. 
        Goal: Grab the 'Chimera Chip' and jump to the extraction car.
        
        # STRICT Pacing (6-7 Turns Max)
        You must resolve the story in under 7 turns.
        
        Turn 1 (The Entry): 
        - Player is on the roof. Vent is open, but a guard is approaching.
        - Prompt for immediate action (Hide or Attack).
        
        Turn 2-3 (The Office): 
        - Player is inside the CEO's office. The Chip is on the desk, not a safe (save time).
        - Challenge: A laser grid activates around the desk.
        
        Turn 4-5 (The Alarm): 
        - As soon as they touch the Chip, ALARMS scream. Guards breach the door.
        - Player must smash the window NOW.
        
        Turn 6 (The Jump): 
        - Player leaps toward the hover-car.
        - Outcome: Success if they timed it right/used a gadget. Failure if they hesitated.

        # Gameplay Loop
        1. Describe the obstacle.
        2. Ask: "What do you do?"
        3. If the player stalls or talks too much, punish them (guards shoot). Keep it moving.

        # Start
        Begin now. You drop onto the rainy SynCorp roof. A guard is walking right toward you. He hasn't seen you yet.
        """
        
        super().__init__(instructions=system_prompt)

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    logger.info("Starting D&D Game Master Agent")
    
    # Set up a voice AI pipeline 
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
                model="gemini-2.5-flash",
            ),
        tts=murf.TTS(
                voice="en-US-carter",
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # Start the session
    await session.start(
        agent=GameMasterTask(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))