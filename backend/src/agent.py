import logging
import json
import os
import random
import asyncio
from typing import List, Optional, Dict, Any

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

# Load scenarios from JSON file
SCENARIOS_FILE = os.path.join(os.path.dirname(__file__), "scenarios.json")
with open(SCENARIOS_FILE, "r") as f:
    SCENARIOS = json.load(f)

class ImprovHostTask(AgentTask[None]):
    def __init__(self, player_name: Optional[str] = None) -> None:
        self.player_name = player_name or "Contestant"
        self.max_rounds = 3
        self.current_round = 0
        self.rounds_history = []
        self.scenarios = random.sample(SCENARIOS, self.max_rounds)
        self.game_phase = "intro" 

        system_prompt = f"""You are the host of a TV improv show called 'Improv Battle'.
        
        # Role
        You are a high-energy, witty, and charismatic game show host.
        Your goal is to guide the player ({self.player_name}) through a series of improv challenges.
        
        # Style
        - High-energy, enthusiastic, and clear.
        - Reactions should be varied: sometimes amused, sometimes unimpressed, sometimes pleasantly surprised.
        - Use light teasing and honest critique, but stay respectful and constructive.
        - Never be abusive or mean-spirited.
        
        # Game Flow
        1. Intro: Welcome {self.player_name} to Improv Battle! Explain the rules briefly.
        2. Rounds: 
           - You MUST use the `next_round` tool to get the scenario. Do NOT invent your own scenarios.
           - Announce the scenario returned by the tool clearly.
           - Say "Action!" to start.
           - Listen to the player.
           - When the player finishes (or you decide it's enough), react.
        3. Reactions:
           - Comment on specific things they said or did.
           - Be specific: "I loved how you committed to the accent" or "You hesitated a bit there."
           - Give a score out of 10 (just for fun).
        4. Summary:
           - After {self.max_rounds} rounds, summarize their performance.
           - Assign them an "Improv Archetype" (e.g., "The Chaos Agent", "The Method Actor").
           - Thank them and sign off.

        # Important
        - Keep the game moving.
        - If the player is silent, prompt them: "Don't be shy, the audience is waiting!"
        - If the player says "stop game" or "end show", end the game gracefully.
        """
        
        super().__init__(instructions=system_prompt)

    @function_tool()
    async def start_game(self) -> str:
        """
        Starts the game and provides the introduction.
        """
        self.game_phase = "intro"
        return f"Welcome to Improv Battle! I'm your host. Are you ready to become an improv legend, {self.player_name}? Here's how it works: I'll give you a scenario, you act it out. Simple as that. Let's get started!"

    @function_tool()
    async def next_round(self) -> str:
        """
        Moves to the next round and provides the scenario.
        """
        if self.current_round >= self.max_rounds:
            return await self.end_game()

        scenario = self.scenarios[self.current_round]
        self.current_round += 1
        self.game_phase = "playing"
        
        return f"Round {self.current_round}! Here is your scenario: {scenario['description']}. Remember, you are playing the role of {scenario['role']}. ... And ACTION!"

    @function_tool()
    async def evaluate_performance(self, player_input: str) -> str:
        """
        Evaluates the player's performance for the current round.
        
        Args:
            player_input: The text of what the player said/acted.
        """
        self.game_phase = "reacting"
        
        self.rounds_history.append({
            "round": self.current_round,
            "scenario": self.scenarios[self.current_round - 1],
            "input": player_input
        })
        
        return "Performance recorded. Reacting now..."

    @function_tool()
    async def end_game(self) -> str:
        """
        Ends the game and provides a summary.
        """
        self.game_phase = "done"
        return "And that's a wrap! Let's see how you did..."

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    logger.info("Starting Improv Battle Agent")
    
    player_name = "rohan"
    if ctx.room.remote_participants:
        p = list(ctx.room.remote_participants.values())[0]
        player_name = p.name or p.identity
        logger.info(f"Found participant: {player_name}")

    # Set up a voice AI pipeline 
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
                model="gemini-2.5-flash",
            ),
        tts=murf.TTS(
                voice="en-US-ken", 
                style="Promo", 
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
        agent=ImprovHostTask(player_name=player_name),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()
    
    # await session.response.create()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))