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


PRODUCTS = [
    {"id": "hoodie-001", "name": "Classic Black Hoodie", "price": 1200, "currency": "INR", "category": "apparel", "color": "black", "size": "M"},
    {"id": "hoodie-002", "name": "Classic Black Hoodie", "price": 1200, "currency": "INR", "category": "apparel", "color": "black", "size": "L"},
    {"id": "mug-001", "name": "Stoneware Coffee Mug", "price": 800, "currency": "INR", "category": "mug", "color": "white"},
    {"id": "mug-002", "name": "Travel Coffee Tumbler", "price": 1500, "currency": "INR", "category": "mug", "color": "blue"},
    {"id": "tshirt-001", "name": "Developer T-Shirt", "price": 900, "currency": "INR", "category": "apparel", "color": "gray", "size": "L"},
    {"id": "cap-001", "name": "Baseball Cap", "price": 500, "currency": "INR", "category": "apparel", "color": "red"},
    {"id": "tshirt-002", "name": "Minimalist White T-Shirt", "price": 850, "currency": "INR", "category": "apparel", "color": "white", "size": "M"},
    {"id": "hoodie-003", "name": "Oversized Navy Hoodie", "price": 1400, "currency": "INR", "category": "apparel", "color": "navy", "size": "XL"},
    {"id": "mug-003", "name": "Glass Tea Cup", "price": 600, "currency": "INR", "category": "mug", "color": "transparent"},
    {"id": "earbuds-001", "name": "Wireless Bluetooth Earbuds", "price": 2499, "currency": "INR", "category": "electronics", "color": "black"},
    {"id": "powerbank-001", "name": "10,000mAh Power Bank", "price": 1999, "currency": "INR", "category": "electronics", "color": "white"},
    {"id": "keyboard-001", "name": "Mechanical Keyboard (RGB)", "price": 4599, "currency": "INR", "category": "electronics", "color": "black"},
    {"id": "mouse-001", "name": "Wireless Silent Mouse", "price": 899, "currency": "INR", "category": "electronics", "color": "gray"},
]


ORDERS_FILE = os.path.join(os.path.dirname(__file__), "orders.json")


class ShoppingAssistantTask(AgentTask[None]):
    def __init__(self) -> None:
        system_prompt = """You are a helpful, efficient, and friendly Voice Shopping Assistant.
        
        # Role
        You help users browse a product catalog and place orders using the Agentic Commerce Protocol (ACP) style.
        
        # Capabilities
        1. Browse Catalog: Use `list_products` to find items based on user queries (category, price, color).
           - Summarize results concisely (Name, Price). Don't read raw JSON.
           - If a user asks for "hoodies", search for category="apparel" or check names.
        2. Place Order: Use `create_order` when the user confirms a purchase.
           - You MUST resolve the specific `product_id` from the context before calling this.
           - If the user says "I'll take the black one", identify which product ID that corresponds to from the previous search.
           - Confirm the order details (Total, Items) after placing it.
        3. Check History: Use `get_last_order` if the user asks "What did I just buy?".

        # Tone
        Professional, polite, and concise. Avoid long monologues.
        
        # Important
        - Always check the catalog before assuming a product exists.
        - If multiple variants exist (e.g., sizes), ask for clarification if the user didn't specify.
        """
        
        super().__init__(instructions=system_prompt)

    @function_tool()
    async def list_products(
        self,
        category: Optional[str] = None,
        max_price: Optional[int] = None,
        color: Optional[str] = None,
    ) -> str:
        """
        Search the product catalog with optional filters. Returns a JSON string of matching products.

        Args:
            category: Filter by category (example: 'mug', 'apparel').
            max_price: Filter by maximum price.
            color: Filter by color.
        """
        logger.info(f"list_products called with category={category}, max_price={max_price}, color={color}")
        results = []
        for p in PRODUCTS:
            if category and category.lower() not in ["*", "all"]:
                cat_lower = category.lower()
                if (cat_lower not in p["category"].lower() and 
                    p["category"].lower() not in cat_lower and 
                    cat_lower not in p["name"].lower()):
                    continue
            
            # Price filter
            if max_price and p["price"] > max_price:
                continue
            
            # Color filter (partial match)
            if color and color.lower() not in ["*", "all"]:
                if color.lower() not in p["color"].lower() and p["color"].lower() not in color.lower():
                    continue
            
            results.append(p)
        
        return json.dumps(results, indent=2)

    @function_tool()
    async def create_order(
        self,
        product_ids: List[str],
        quantities: List[int],
    ) -> str:
        """
        Create a new order for the specified products. Returns the created order as a JSON string.

        Args:
            product_ids: List of product IDs to purchase.
            quantities: List of quantities corresponding to each product ID.
        """
        logger.info(f"create_order called with product_ids={product_ids}, quantities={quantities}")
        
        if len(product_ids) != len(quantities):
            return json.dumps({"error": "Mismatch between product_ids and quantities length"})

        line_items = []
        total_price = 0
        currency = "INR" 

        for pid, qty in zip(product_ids, quantities):
            product = next((p for p in PRODUCTS if p["id"] == pid), None)
            if not product:
                return json.dumps({"error": f"Product ID {pid} not found"})
            
            line_items.append({
                "product_id": pid,
                "name": product["name"],
                "price": product["price"],
                "quantity": qty,
                "subtotal": product["price"] * qty
            })
            total_price += product["price"] * qty
            currency = product["currency"]

        order = {
            "id": str(uuid.uuid4()),
            "created_at": datetime.utcnow().isoformat(),
            "items": line_items,
            "total": total_price,
            "currency": currency,
        }

        # Persist to file
        all_orders = []
        if os.path.exists(ORDERS_FILE):
            try:
                with open(ORDERS_FILE, "r") as f:
                    all_orders = json.load(f)
            except json.JSONDecodeError:
                pass 

        all_orders.append(order)
        with open(ORDERS_FILE, "w") as f:
            json.dump(all_orders, f, indent=2)

        return json.dumps(order, indent=2)

    @function_tool()
    async def get_last_order(self) -> str:
        """
        Retrieve the most recent order placed. Returns the order as a JSON string or a message if no orders exist.
        """
        logger.info("get_last_order called")
        if not os.path.exists(ORDERS_FILE):
            return "No orders found."
        
        try:
            with open(ORDERS_FILE, "r") as f:
                all_orders = json.load(f)
                if not all_orders:
                    return "No orders found."
                return json.dumps(all_orders[-1], indent=2)
        except Exception as e:
            return f"Error reading orders: {str(e)}"

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    logger.info("Starting E-commerce Shopping Agent")
    
    # Set up a voice AI pipeline 
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
                model="gemini-2.5-flash",
            ),
        tts=murf.TTS(
                voice="en-IN-tanushree",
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
        agent=ShoppingAssistantTask(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))