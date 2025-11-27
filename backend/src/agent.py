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

# Load Catalog
CATALOG_PATH = os.path.join(os.path.dirname(__file__), "../data/catalog.json")
try:
    with open(CATALOG_PATH, "r") as f:
        CATALOG = json.load(f)
except FileNotFoundError:
    logger.error(f"Catalog file not found at {CATALOG_PATH}")
    CATALOG = []

# Recipe Mapping 
RECIPES = {
    "peanut butter sandwich": ["bread", "peanut butter"],
    "egg roll": ["organic egg", "flour", "potato", "onion"],
    "breakfast": ["bread", "cow milk", "strawberry jam"],
    "snack": ["potato chips", "cola"],
    "spiced lentil soup": ["lentils", "tomato", "onion", "garlic", "cumin", "coriander"],
    "chickpea curry": ["chickpeas", "tomato", "onion", "garlic", "ginger", "cumin", "turmeric"],
    "vegetable pulao": ["rice", "carrot", "peas", "bell pepper", "onion", "cumin", "garlic"],
}


class FoodOrderingTask(AgentTask[None]):
    def __init__(self) -> None:
        self._session_id = str(uuid.uuid4())
        self._cart: Dict[str, Dict[str, Any]] = {} # item_name -> {quantity, price, ...}
        
        # Create a list of item names for the prompt
        item_names = ", ".join([item["name"] for item in CATALOG])
        
        system_prompt = f"""You are a friendly Food & Grocery Ordering Assistant for 'Kolkata Grocery Market'.
        
        Your goal is to help users order groceries, snacks, and prepared foods.
        
        # Capabilities
        - You can add items to the user's cart.
        - You can remove items or update quantities.
        - You can list the current cart contents.
        - You can intelligently handle requests like "I need ingredients for a peanut butter sandwich" by adding all necessary items. You can also handle quantities for these requests (e.g., "ingredients for 5 sandwiches").
        - You can place the order when the user is done.

        # Catalog
        You have access to the following items: {item_names}.
        If a user asks for something, check if it's in this list.
        
        # Conversational Flow
        1. Greet the user and explain what you can do.
        2. Ask what they would like to order.
        3. Use tools to manage the cart. ALWAYS confirm what you added/removed verbally.
        4. If the user asks for a dish/recipe (e.g., "ingredients for pasta"), use the `add_ingredients_for_dish` tool.
        5. When the user says they are done (e.g., "That's all", "Place order"), use the `place_order` tool.
        6. Confirm the order total and that it has been placed.

        # Output Rules
        - Respond in plain text.
        - Be helpful and polite.
        - If a user asks for something not in the catalog, politely apologize and say you don't carry it.
        """
        
        super().__init__(instructions=system_prompt)

    def _find_item_in_catalog(self, item_name: str) -> Optional[Dict[str, Any]]:
        """Helper to find an item in the catalog by name (case-insensitive partial match)."""
        item_name_lower = item_name.lower().strip()
        
        # Exact match (case-insensitive)
        for item in CATALOG:
            if item["name"].lower() == item_name_lower:
                return item
                
        # Substring match
        for item in CATALOG:
            if item_name_lower in item["name"].lower():
                return item
        
        # Simple singularization (remove 's' or 'es')
        if item_name_lower.endswith("s"):
            singular = item_name_lower[:-1]
            for item in CATALOG:
                if singular in item["name"].lower():
                    return item
        
        if item_name_lower.endswith("es"):
            singular = item_name_lower[:-2]
            for item in CATALOG:
                if singular in item["name"].lower():
                    return item
                    
        return None

    @function_tool()
    async def add_to_cart(self, item_name: str, quantity: int = 1):
        """
        Add an item to the cart.
        
        Args:
            item_name: The name of the item to add.
            quantity: The number of items to add (default 1).
        """
        item = self._find_item_in_catalog(item_name)
        if not item:
            return f"Sorry, I couldn't find '{item_name}' in our catalog."
        
        real_name = item["name"]
        if real_name in self._cart:
            self._cart[real_name]["quantity"] += quantity
        else:
            self._cart[real_name] = {
                "item": item,
                "quantity": quantity
            }
        
        return f"Added {quantity} x {real_name} to your cart."

    @function_tool()
    async def remove_from_cart(self, item_name: str):
        """
        Remove an item from the cart.
        
        Args:
            item_name: The name of the item to remove.
        """
        # Try to find the key in the cart
        target_key = None
        for key in self._cart.keys():
            if item_name.lower() in key.lower():
                target_key = key
                break
        
        if target_key:
            del self._cart[target_key]
            return f"Removed {target_key} from your cart."
        else:
            return f"Item '{item_name}' is not in your cart."

    @function_tool()
    async def get_cart_details(self):
        """
        Get the current contents of the cart and the total price.
        """
        if not self._cart:
            return "Your cart is empty."
        
        details = []
        total = 0.0
        for name, data in self._cart.items():
            qty = data["quantity"]
            price = data["item"]["price"]
            subtotal = qty * price
            total += subtotal
            details.append(f"{qty} x {name} (₹{price:.2f} ea) = ₹{subtotal:.2f}")
        
        return "\n".join(details) + f"\nTotal: ₹{total:.2f}"

    @function_tool()
    async def add_ingredients_for_dish(self, dish_name: str, quantity: int = 1):
        """
        Add all ingredients for a specific dish or recipe to the cart.
        
        Args:
            dish_name: The name of the dish (e.g., "peanut butter sandwich", "pasta", "tacos").
            quantity: The number of servings/sets of ingredients to add (default 1).
        """
        # Simple fuzzy matching for recipes
        matched_recipe = None
        for recipe_key in RECIPES.keys():
            if recipe_key in dish_name.lower() or dish_name.lower() in recipe_key:
                matched_recipe = recipe_key
                break
        
        if not matched_recipe:
            return f"Sorry, I don't have a recipe for '{dish_name}'. I can help you with peanut butter sandwiches, egg rolls, breakfast, snacks, spiced lentil soup, chickpea curry, or vegetable pulao."
        
        ingredients = RECIPES[matched_recipe]
        added_items = []
        for ingredient_name in ingredients:
            await self.add_to_cart(ingredient_name, quantity)
            added_items.append(ingredient_name)
            
        return f"Added ingredients for {quantity} x {matched_recipe}: {', '.join(added_items)}."

    @function_tool()
    async def place_order(self):
        """
        Place the order, save it to a file, and clear the cart.
        """
        if not self._cart:
            return "Your cart is empty. I cannot place an empty order."
        
        order_id = str(uuid.uuid4())[:6]
        timestamp = datetime.now().isoformat()
        
        items_list = []
        total_price = 0.0
        
        for name, data in self._cart.items():
            qty = data["quantity"]
            price = data["item"]["price"]
            subtotal = qty * price
            total_price += subtotal
            items_list.append({
                "name": name,
                "id": data["item"]["id"],
                "quantity": qty,
                "unit_price": price,
                "subtotal": subtotal
            })
            
        order_data = {
            "order_id": order_id,
            "timestamp": timestamp,
            "items": items_list,
            "total_price": round(total_price, 2),
            "status": "placed"
        }
        
        # Ensure orders directory exists
        orders_dir = os.path.join(os.path.dirname(__file__), "../data/orders")
        os.makedirs(orders_dir, exist_ok=True)
        
        filename = f"order_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(orders_dir, filename)
        
        try:
            with open(filepath, "w") as f:
                json.dump(order_data, f, indent=2)
            
            # Clear cart
            self._cart = {}
            
            return f"Order placed successfully! Order ID: {order_id}. Total: ₹{total_price:.2f}. Saved to {filename}."
        except Exception as e:
            logger.error(f"Failed to save order: {e}")
            return f"Failed to place order due to a system error: {e}"


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    logger.info("Starting Food & Grocery Ordering Agent")
    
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
        agent=FoodOrderingTask(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))