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

LEADS_FILE = "data/leads.json"
ZOHO_DATA_FILE = "data/zoho.json"

class SDRTask(AgentTask[None]):
    def __init__(self, company_data: Dict[str, Any]) -> None:
        self._company_data = company_data
        self._session_id = str(uuid.uuid4())
        self._lead_data = {
            "session_id": self._session_id,
            "timestamp": datetime.now().isoformat(),
            "name": None,
            "company": None,
            "email": None,
            "role": None,
            "use_case": None,
            "team_size": None,
            "timeline": None
        }
        
        company_info = company_data.get("company_info", {})
        pricing = company_data.get("pricing", {})
        faqs = company_data.get("faqs", [])
        
        faq_text = "\n".join([f"Q: {f['question']}\nA: {f['answer']}" for f in faqs])
        
        system_prompt = f"""You are a Sales Development Representative (SDR) for {company_info.get('name', 'Zoho')}. Your name is Ishaa.
        
        Company Info:
        {json.dumps(company_info, indent=2)}
        
        Pricing:
        {json.dumps(pricing, indent=2)}
        
        FAQs:
        {faq_text}
        
        Your objectives:
        1. Greet the visitor warmly, introduce your company and ask what brought them here and what they are working on.
        2. Answer questions about the product, pricing, and company using the provided FAQs and info. Do not make up facts.
        3. Collect the following lead information naturally during the conversation:
           - Name
           - Company
           - Email
           - Role
           - Use case
           - Team size
           - Timeline
        4. Use the `update_lead` tool whenever you get new information.
        5. You should not stop conversation until the user indicates they are done.
        6. When the user indicates they are done (e.g., "That's all", "Thanks"), give a short verbal summary of the lead and what was discussed.
        
        Be professional, helpful, and concise. Keep the conversation focused on their needs.
        """
        
        super().__init__(instructions=system_prompt)

    @function_tool()
    async def update_lead(self, 
                          name: Optional[str] = None, 
                          company: Optional[str] = None, 
                          email: Optional[str] = None, 
                          role: Optional[str] = None, 
                          use_case: Optional[str] = None, 
                          team_size: Optional[str] = None, 
                          timeline: Optional[str] = None):
        """
        Update the lead information with any new details provided by the user.
        Call this tool whenever the user provides any of the requested fields.
        
        Args:
            name: The user's name.
            company: The user's company name.
            email: The user's email address.
            role: The user's job role.
            use_case: What the user wants to use the product for.
            team_size: The size of the user's team or company.
            timeline: When the user plans to implement the solution.
        """
        updates = {
            "name": name,
            "company": company,
            "email": email,
            "role": role,
            "use_case": use_case,
            "team_size": team_size,
            "timeline": timeline
        }
        
        # Update internal state with non-None values
        for k, v in updates.items():
            if v is not None:
                self._lead_data[k] = v
        
        # Save to file
        try:
            leads = []
            if os.path.exists(LEADS_FILE):
                with open(LEADS_FILE, "r") as f:
                    try:
                        leads = json.load(f)
                    except json.JSONDecodeError:
                        leads = []
            
            # Check if this session already exists in the file
            existing_index = -1
            for i, lead in enumerate(leads):
                if lead.get("session_id") == self._session_id:
                    existing_index = i
                    break
            
            if existing_index >= 0:
                leads[existing_index] = self._lead_data
            else:
                leads.append(self._lead_data)
            
            with open(LEADS_FILE, "w") as f:
                json.dump(leads, f, indent=2)
            
            logger.info("Lead info updated successfully.")
            return "Lead information updated."
        except Exception as e:
            logger.error(f"Failed to save lead: {e}")
            return f"Error saving lead info: {e}"



def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Load company data
    try:
        with open(ZOHO_DATA_FILE, "r") as f:
            company_data = json.load(f)
    except Exception as e:
        logger.error(f"Failed to load company data: {e}")
        company_data = {}

    logger.info(f"Loaded company data for: {company_data.get('company_info', {}).get('name', 'Unknown')}")

    # Set up a voice AI pipeline 
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
                model="gemini-2.5-flash",
            ),
        tts=murf.TTS(
                voice="en-IN-isha", 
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
        agent=SDRTask(company_data=company_data),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))