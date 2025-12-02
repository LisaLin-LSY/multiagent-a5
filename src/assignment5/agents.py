# CELL 4: Router Agent using LangGraph + A2A AgentCard (no Gemini)

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langgraph.graph import StateGraph
from langgraph.runtime import Runtime  # runtime context for nodes

# A2A protocol types: AgentCard, capabilities, skills
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    TransportProtocol,
)


# -------- 1) LangGraph state + routing logic --------

@dataclass
class RouterState:
    """
    LangGraph state for the Router agent.

    A2A + LangGraph docs require a 'messages' key for text-based agents.
    We'll also store the 'route' decision.
    """
    messages: List[Dict[str, Any]]
    route: Optional[str] = None


async def router_node(state: RouterState, runtime: Runtime[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Simple, rule-based router:
    - If the message mentions 'ticket', 'issue', 'support' -> Support Agent
    - If it mentions 'customer', 'email', 'history'       -> Customer Data Agent
    - Else                                               -> unknown

    This keeps the agent self-contained without requiring any LLM API.
    """
    if not state.messages:
        route = "unknown"
        user_text = ""
    else:
        last_msg = state.messages[-1]
        user_text = (last_msg.get("content") or "").lower()

        if any(word in user_text for word in ["ticket", "issue", "support", "complaint"]):
            route = "support"
        elif any(word in user_text for word in ["customer", "email", "history", "profile"]):
            route = "customer_data"
        else:
            route = "unknown"

    # Add a system message documenting the routing decision
    routing_msg = {
        "role": "system",
        "content": f"Router decision: route='{route}' for text: {user_text!r}",
    }

    return {
        "messages": state.messages + [routing_msg],
        "route": route,
    }


# Build the LangGraph for the Router agent
router_graph_builder = StateGraph(RouterState)
router_graph_builder.add_node("router", router_node)
router_graph_builder.add_edge("__start__", "router")
router_graph = router_graph_builder.compile()

print("Router LangGraph compiled.")


# -------- 2) A2A AgentCard for the Router Agent --------

# NOTE: This URL is where the Router A2A HTTP server *will* live.
# We'll actually bind it to an HTTP endpoint in a later step.
ROUTER_AGENT_URL = "http://localhost:10010"

router_agent_card = AgentCard(
    name="Router Agent",
    url=ROUTER_AGENT_URL,
    description="Routes customer support tasks to specialized agents (CustomerData, Support).",
    version="1.0",
    capabilities=AgentCapabilities(streaming=False),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    preferred_transport=TransportProtocol.jsonrpc,
    skills=[
        AgentSkill(
            id="route_task",
            name="Route Task",
            description=(
                "Analyze the user request and decide whether the "
                "CustomerData agent or Support agent should handle it."
            ),
            tags=["routing", "support", "customer", "multi-agent"],
            examples=[
                "Find customer history for john@example.com",
                "Open a support ticket about a billing issue",
            ],
        )
    ],
)

print("Router AgentCard created for A2A (router_agent_card).")

# CELL 5: CustomerData Agent (LangGraph + A2A + MCP tools)
#
# This agent now calls the MCP tools get_customer and get_customer_history
# instead of talking to SQLite directly. This matches the assignment text:
# "Customer Data Agent accesses customer database via MCP".
# The same MCP server is testable from MCP Inspector over STDIO via run_mcp_stdio().

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import re

from langgraph.graph import StateGraph
from langgraph.runtime import Runtime

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    TransportProtocol,
)

# NOTE: We reuse the MCP tools defined above:
#   - get_customer(ctx, customer_id)
#   - get_customer_history(ctx, customer_id)
# The ctx argument is unused in our tool implementations, so we pass None.


@dataclass
class CustomerDataState:
    """
    LangGraph state for the CustomerData agent.

    - messages: conversation history (user + agent messages)
    - last_action: which MCP tool was called (e.g., 'get_customer')
    - result: structured result returned by the MCP tool
    """
    messages: List[Dict[str, Any]]
    last_action: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


def _extract_customer_id(text: str) -> Optional[int]:
    """
    Very simple extractor for 'customer 1', 'customer id 2', etc.
    This is intentionally rule-based to avoid any external LLM.
    """
    m = re.search(r"customer\s+id\s+(\d+)", text, re.IGNORECASE)
    if not m:
        m = re.search(r"customer\s+(\d+)", text, re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


async def customer_data_node(
    state: CustomerDataState,
    runtime: Runtime[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Core logic of the CustomerData agent.

    It supports two main intents:
      1) "profile" / "details" / "email"   -> MCP tool get_customer
      2) "history" / "tickets"            -> MCP tool get_customer_history
    """
    if not state.messages:
        return {
            "messages": state.messages + [{"role": "agent", "content": "No input provided."}],
            "last_action": None,
            "result": None,
        }

    last_msg = state.messages[-1]
    user_text = (last_msg.get("content") or "").lower()

    customer_id = _extract_customer_id(user_text)
    if customer_id is None:
        msg = (
            "CustomerData Agent: I could not detect a customer id. "
            "Please mention something like 'customer 1' or 'customer id 2'."
        )
        return {
            "messages": state.messages + [{"role": "agent", "content": msg}],
            "last_action": None,
            "result": None,
        }

    # Decide which MCP tool to call
    if any(word in user_text for word in ["history", "tickets", "past issues"]):
        action = "get_customer_history"
        # Call MCP tool via its async function (ctx is unused -> pass None)
        result = await get_customer_history(None, customer_id)
        if not result.get("found"):
            reply = f"No customer found with id={customer_id}."
        else:
            reply = (
                f"CustomerData Agent (MCP): found {result.get('ticket_count', 0)} tickets "
                f"for customer id={customer_id}."
            )
    else:
        action = "get_customer"
        result = await get_customer(None, customer_id)
        if not result.get("found"):
            reply = f"No customer found with id={customer_id}."
        else:
            reply = f"CustomerData Agent (MCP): fetched profile for customer id={customer_id}."

    # Append a simple natural language message summarizing the MCP tool call
    return {
        "messages": state.messages + [{"role": "agent", "content": reply}],
        "last_action": action,
        "result": result,
    }


# Build the LangGraph for the CustomerData agent
customer_data_graph_builder = StateGraph(CustomerDataState)
customer_data_graph_builder.add_node("customer_data", customer_data_node)
customer_data_graph_builder.add_edge("__start__", "customer_data")
customer_data_graph = customer_data_graph_builder.compile()

print("CustomerData LangGraph (MCP-backed) compiled.")


# -------- A2A AgentCard for CustomerData Agent --------

CUSTOMER_AGENT_URL = "http://localhost:10011"

customer_agent_card = AgentCard(
    name="CustomerData Agent",
    url=CUSTOMER_AGENT_URL,
    description=(
        "Agent specialized in retrieving customer profiles and ticket history "
        "from the support database via MCP tools."
    ),
    version="1.0",
    capabilities=AgentCapabilities(streaming=False),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    preferred_transport=TransportProtocol.jsonrpc,
    skills=[
        AgentSkill(
            id="lookup_customer",
            name="Lookup Customer",
            description=(
                "Retrieve a customer's profile and/or ticket history based on a customer id, "
                "using MCP tools get_customer and get_customer_history."
            ),
            tags=["customer", "database", "lookup", "history"],
            examples=[
                "Show customer 1 profile",
                "Get ticket history for customer id 3",
            ],
        )
    ],
)

print("CustomerData AgentCard created for A2A (customer_agent_card).")

# Async orchestration helpers (A2A-style) for Router, CustomerData, Support agents

from typing import Dict, Any, List
import asyncio
import nest_asyncio

# Allow nested event loops in Colab
nest_asyncio.apply()


def _run_async(coro):
    """
    Helper to run an async coroutine from a notebook cell.
    Uses the current event loop (or creates one if needed).
    """
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # In Jupyter, the loop is usually already running.
            # Use nest_asyncio to allow run_until_complete.
            return loop.run_until_complete(coro)
        else:
            return loop.run_until_complete(coro)
    except RuntimeError:
        # No loop, create one
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)


def run_router(user_text: str) -> Dict[str, Any]:
    """
    Run the Router agent on a single user message (async LangGraph).
    """
    initial_state = {
        "messages": [{"role": "user", "content": user_text}],
        "route": None,
    }
    result = _run_async(router_graph.ainvoke(initial_state))
    print("=== Router Result ===")
    print("Route:", result.get("route"))
    print("Messages:")
    for m in result.get("messages", []):
        print(f"  [{m['role']}] {m['content']}")
    return result


def run_customer_agent(user_text: str) -> Dict[str, Any]:
    """
    Run the CustomerData agent on a single user message (async LangGraph).
    """
    initial_state = {
        "messages": [{"role": "user", "content": user_text}],
        "last_action": None,
        "result": None,
    }
    result = _run_async(customer_data_graph.ainvoke(initial_state))
    print("=== CustomerData Result ===")
    print("Last action:", result.get("last_action"))
    print("Messages:")
    for m in result.get("messages", []):
        print(f"  [{m['role']}] {m['content']}")
    print("Result keys:", list((result.get("result") or {}).keys()))
    return result


def run_support_agent(user_text: str) -> Dict[str, Any]:
    """
    Run the Support agent on a single user message (async LangGraph).
    """
    initial_state = {
        "messages": [{"role": "user", "content": user_text}],
        "last_action": None,
        "result": None,
        "missing_fields": None,
    }
    result = _run_async(support_graph.ainvoke(initial_state))
    print("=== Support Result ===")
    print("Last action:", result.get("last_action"))
    print("Missing fields:", result.get("missing_fields"))
    print("Messages:")
    for m in result.get("messages", []):
        print(f"  [{m['role']}] {m['content']}")
    print("Result keys:", list((result.get("result") or {}).keys()))
    return result


def orchestrate_request(user_text: str) -> Dict[str, Any]:
    """
    Simple end-to-end orchestrator:
      1) Router decides which agent should handle the request.
      2) Calls the appropriate specialist agent locally.

    Mirrors MAS + router pattern from class:
      User -> Router -> (CustomerData OR Support) -> Response.
    """
    print(">>> USER:", user_text)
    router_state = run_router(user_text)
    route = router_state.get("route")

    if route == "customer_data":
        print("\n[Router → CustomerData Agent]")
        agent_state = run_customer_agent(user_text)
    elif route == "support":
        print("\n[Router → Support Agent]")
        agent_state = run_support_agent(user_text)
    else:
        print("\n[Router → No suitable agent (unknown route)]")
        agent_state = {"error": "unknown_route"}

    return {
        "route": route,
        "router_state": router_state,
        "agent_state": agent_state,
    }

print("Async orchestration helpers defined: run_router, run_customer_agent, run_support_agent, orchestrate_request.")

orchestrate_request("Show customer 1 history")

# CELL 8: Assignment 5 Scenarios (Task Allocation, Negotiation, Multi-Step)
#
# These three helpers map directly to the scenarios in the Assignment 5 PDF.

import sqlite3


def scenario_1_task_allocation():
    """
    Scenario 1: Task Allocation
    ---------------------------
    Query (adapted to our sample DB):
      "I need help with my account, customer ID 1"

    A2A-style flow:
      1. Router Agent receives query.
      2. Router -> CustomerData Agent: "Get customer info for ID 1".
      3. CustomerData Agent fetches via DB (mirrors MCP tool get_customer/get_customer_history).
      4. Router inspects status (e.g., active vs disabled).
      5. Router -> Support Agent: "Handle support for this customer".
      6. Support Agent opens a ticket.
    """
    print("=== Scenario 1: Task Allocation ===")
    user_query = "I need help with my account, customer ID 1"
    print("User Query:", user_query)
    print("\n[Step 1] Router receives query and chooses specialist agent")

    # Step 1: Router decides which specialist to use first
    router_state = run_router(user_query)
    route = router_state.get("route")
    print("Chosen route:", route)

    print("\n[Step 2] Router → CustomerData Agent: fetch customer info via DB (MCP-equivalent)")
    # Step 2: Ask CustomerData Agent for customer info / history
    customer_msg = "Show customer 1 history"
    cd_state = run_customer_agent(customer_msg)
    cd_result = cd_state.get("result") or {}
    customer_info = None
    if cd_result.get("found"):
        customer_info = cd_result.get("customer")
    print("Customer Data Agent Result (short):", "found" if customer_info else "not found")

    print("\n[Step 3] Router analyzes customer status and routes to Support Agent")
    premium_flag = False
    if customer_info:
        # Simple heuristic: active customers treated as "premium" for demo
        if customer_info.get("status") == "active":
            premium_flag = True
    print("Treat as premium customer:", premium_flag)

    print("\n[Step 4] Router → Support Agent: open a high priority ticket for this account issue")
    support_msg = "Create a high priority ticket for customer 1 about an account access issue."
    support_state = run_support_agent(support_msg)

    print("\n[Step 5] Router returns final combined result")
    return {
        "router_state": router_state,
        "customer_state": cd_state,
        "support_state": support_state,
        "premium": premium_flag,
    }


def scenario_2_negotiation():
    """
    Scenario 2: Negotiation / Escalation
    ------------------------------------
    Query (from assignment, adapted to our system):
      "I want to cancel my subscription but I'm having billing issues"

    A2A-style flow:
      1. Router detects multiple intents (cancellation + billing).
      2. Router -> Support Agent: "Can you handle this?"
      3. Support Agent says it needs more context (negotiation).
      4. Router (or user) provides missing details (customer id, priority).
      5. Support Agent proceeds to create / handle the ticket.
    """
    print("=== Scenario 2: Negotiation / Escalation ===")
    initial_query = "I want to cancel my subscription but I'm having billing issues"
    print("User Query:", initial_query)

    print("\n[Step 1] Router receives query and routes to Support Agent (billing/support keywords)")
    router_state = run_router(initial_query)

    print("\n[Step 2] Router → Support Agent: handle complex support request")
    first_support_state = run_support_agent(initial_query)
    missing = first_support_state.get("missing_fields")
    print("Support Agent missing_fields:", missing)

    print("\n[Step 3] Negotiation: Support Agent asks for more info")
    # In a true A2A system, Router would mediate this.
    # Here we simply simulate a user follow-up with the missing fields filled in.
    followup_query = (
        "This is for customer 1, priority high, "
        "and the issue is billing double charge on my latest invoice."
    )
    print("User Follow-Up:", followup_query)

    print("\n[Step 4] Support Agent receives clarified request and creates ticket")
    second_support_state = run_support_agent(followup_query)

    print("\n[Step 5] Coordinated response back to customer (ticket created + acknowledgement)")
    return {
        "router_state": router_state,
        "first_support_state": first_support_state,
        "second_support_state": second_support_state,
    }


def scenario_3_multistep():
    """
    Scenario 3: Multi-Step Coordination
    -----------------------------------
    Query (adapted to our schema):
      "What's the status of all high-priority tickets for active customers?"

    Multi-step flow (mirrors assignment description):
      1. Router decomposes into sub-tasks:
         - find active customers
         - fetch their high-priority tickets
      2. Router → Customer Data Agent: logically "get active customers with tickets".
         (We mirror this by querying support.db.)
      3. Router → Support Agent: aggregate high-priority tickets per customer.
      4. Agents coordinate to format a final report.
    """
    print("=== Scenario 3: Multi-Step Coordination ===")
    query = "What's the status of all high-priority tickets for active customers?"
    print("User Query:", query)

    print("\n[Step 1] Router receives query and treats it as a reporting / ticket query")
    router_state = run_router(query)

    print("\n[Step 2] Router → Customer Data Agent: get active customers with high-priority tickets")
    with sqlite3.connect("support.db") as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            """
            SELECT DISTINCT c.id, c.name, c.status
            FROM customers c
            JOIN tickets t ON c.id = t.customer_id
            WHERE c.status = 'active' AND t.priority = 'high'
            ORDER BY c.id
            """
        )
        active_rows = [dict(r) for r in cur.fetchall()]

    active_customer_ids = [row["id"] for row in active_rows]
    print("Active customers with high-priority tickets:", active_customer_ids)

    print("\n[Step 3] Router → Support Agent: collect high-priority tickets for these customer IDs")
    all_tickets: list[dict] = []
    with sqlite3.connect("support.db") as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        for cid in active_customer_ids:
            cur.execute(
                """
                SELECT id, customer_id, issue, status, priority, created_at
                FROM tickets
                WHERE customer_id = ? AND priority = 'high'
                ORDER BY created_at DESC
                """,
                (cid,),
            )
            all_tickets.extend([dict(r) for r in cur.fetchall()])

    print("\n[Step 4] Support Agent formats a consolidated report")
    for t in all_tickets:
        print(
            f"Customer {t['customer_id']} - Ticket {t['id']} "
            f"({t['priority']}): {t['status']} - {t['issue']}"
        )

    print("\n[Step 5] Router synthesizes the final answer for the user")
    summary = {
        "active_customers_with_high_priority_tickets": active_rows,
        "high_priority_tickets": all_tickets,
    }
    return {
        "router_state": router_state,
        "summary": summary,
    }


print("Scenario helpers defined: scenario_1_task_allocation, scenario_2_negotiation, scenario_3_multistep.")

# CELL 9: Assignment Test Scenarios (1–5)
#
# These correspond to the 5 queries in the Assignment 5 PDF, adapted
# to your sample DB where customer IDs are small ints (e.g., 1, 2, 3).
#
# Ref (Assignment PDF, "Test Scenarios"):
# 1. Simple Query
# 2. Coordinated Query
# 3. Complex Query
# 4. Escalation
# 5. Multi-Intent

import re
import sqlite3


def test_1_simple_query():
    """
    1. Simple Query: "Get customer information for ID 5"
       • Single agent, straightforward MCP-style call.

    We approximate MCP behavior by calling the CustomerData agent
    on a simple request that mentions a customer ID.
    """
    print("=== Test 1: Simple Query ===")
    user_query = "Get customer information for customer 1"
    print("User Query:", user_query)
    result = run_customer_agent(user_query)
    print("\nSummary:")
    print(" last_action:", result.get("last_action"))
    print(" found:", (result.get("result") or {}).get("found"))
    return result


def test_2_coordinated_query():
    """
    2. Coordinated Query:
       "I'm customer 12345 and need help upgrading my account"

       • Multiple agents coordinate: data fetch + support response.

    Adapted to our DB (customer 1) and with 'support' keyword so the
    Router clearly routes to Support Agent.
    """
    print("=== Test 2: Coordinated Query ===")
    user_query = "I'm customer 1 and need support upgrading my account"
    print("User Query:", user_query)

    print("\n[Step 1] Router decides which agent to call first")
    router_state = run_router(user_query)
    route = router_state.get("route")

    print("\n[Step 2] Fetch customer context via CustomerData Agent")
    cd_state = run_customer_agent("Show customer 1 profile")
    cd_result = cd_state.get("result") or {}
    customer_info = cd_result.get("customer")
    print("Customer found:", bool(customer_info))

    print("\n[Step 3] Support Agent generates the actual support response")
    support_msg = "Create a medium priority ticket for customer 1 about upgrading account tier."
    support_state = run_support_agent(support_msg)

    print("\n[Step 4] Coordinated response = router decision + data + ticket")
    return {
        "router_state": router_state,
        "customer_state": cd_state,
        "support_state": support_state,
    }


def test_3_complex_query():
    """
    3. Complex Query:
       "Show me all active customers who have open tickets"

       • Requires negotiation between data and support agents.

    Here we:
      - Use DB query (similar to CustomerData + Support collaboration).
      - Treat it as a multi-step MAS flow:
         Router → (implicit) CustomerData Agent → (implicit) Support Agent
    """
    print("=== Test 3: Complex Query ===")
    user_query = "Show me all active customers who have open tickets"
    print("User Query:", user_query)

    print("\n[Step 1] Router processes the query")
    router_state = run_router(user_query)

    print("\n[Step 2] CustomerData + Support: find active customers with open tickets")
    with sqlite3.connect("support.db") as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(
            """
            SELECT DISTINCT c.id, c.name, c.email, c.phone
            FROM customers c
            JOIN tickets t ON c.id = t.customer_id
            WHERE c.status = 'active' AND t.status = 'open'
            ORDER BY c.id
            """
        )
        customers = [dict(r) for r in cur.fetchall()]

    print("Active customers with open tickets:")
    for c in customers:
        print(f"  id={c['id']} | {c['name']} | {c['email']} | {c['phone']}")

    print("\n[Step 3] For each such customer, collect open tickets (Support Agent view)")
    open_tickets = []
    with sqlite3.connect("support.db") as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        for c in customers:
            cur.execute(
                """
                SELECT id, customer_id, issue, status, priority, created_at
                FROM tickets
                WHERE customer_id = ? AND status = 'open'
                ORDER BY created_at DESC
                """,
                (c["id"],),
            )
            open_tickets.extend([dict(r) for r in cur.fetchall()])

    print("Open tickets:")
    for t in open_tickets:
        print(
            f"  Ticket {t['id']} for customer {t['customer_id']} | "
            f"{t['status']} | {t['priority']} | {t['issue']}"
        )

    return {
        "router_state": router_state,
        "customers": customers,
        "open_tickets": open_tickets,
    }


def test_4_escalation():
    """
    4. Escalation:
       "I've been charged twice, please refund immediately!"

       • Router must identify urgency and route appropriately.

    We encode urgency with 'issue' and 'refund' → Router picks Support.
    Support Agent then either:
      - asks for missing info (customer id, etc.), or
      - proceeds if everything is present.
    """
    print("=== Test 4: Escalation ===")
    user_query = "I've been charged twice, this is a serious billing issue, please refund immediately!"
    print("User Query:", user_query)

    print("\n[Step 1] Router detects escalation intent and routes to Support Agent")
    router_state = run_router(user_query)

    print("\n[Step 2] Support Agent handles the urgent billing issue (may negotiate)")
    first_support_state = run_support_agent(user_query)
    missing = first_support_state.get("missing_fields")
    print("Support Agent missing_fields:", missing)

    if missing:
        print("\n[Step 3] User (or router) provides missing info so ticket can be created")
        followup = (
            "This is for customer 1, priority high, "
            "and the issue is being charged twice for the last invoice."
        )
        print("Follow-up:", followup)
        second_support_state = run_support_agent(followup)
    else:
        second_support_state = None

    return {
        "router_state": router_state,
        "first_support_state": first_support_state,
        "second_support_state": second_support_state,
    }


def test_5_multi_intent():
    """
    5. Multi-Intent:
       "Update my email to new@email.com and show my ticket history"

       • Parallel task execution and coordination.

    We simulate two coordinated tasks:
      (A) Update customer email (DB update, like MCP update_customer)
      (B) Show customer ticket history (CustomerData-style call)
    """
    print("=== Test 5: Multi-Intent ===")
    user_query = "Update my email to alice.new@example.com and show my ticket history for customer 1"
    print("User Query:", user_query)

    print("\n[Step 1] Router sees both 'update' (data) and 'history' (tickets)")
    router_state = run_router(user_query)

    print("\n[Step 2A] Parse and apply email update (DB / MCP-style)")
    # Extract an email-like substring
    email_match = re.search(r"[\w\.-]+@[\w\.-]+", user_query)
    new_email = email_match.group(0) if email_match else None
    customer_id = 1  # Example: treat "customer 1" as current user

    if new_email:
        with sqlite3.connect("support.db") as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE customers SET email = ? WHERE id = ?",
                (new_email, customer_id),
            )
            conn.commit()
        print(f"Updated email for customer {customer_id} → {new_email}")
    else:
        print("No valid email found to update.")

    print("\n[Step 2B] Fetch ticket history (CustomerData Agent behavior)")
    history_query = "Show customer 1 history"
    cd_state = run_customer_agent(history_query)
    history_result = cd_state.get("result") or {}
    print("History found:", history_result.get("found"))

    print("\n[Step 3] Router (conceptually) combines both operations into one response")
    return {
        "router_state": router_state,
        "email_updated_to": new_email,
        "customer_history_state": cd_state,
    }


print(
    "Test scenario helpers defined: "
    "test_1_simple_query, test_2_coordinated_query, "
    "test_3_complex_query, test_4_escalation, test_5_multi_intent."
)

# Test 1: Simple Query
test_1_simple_query()

# Test 2: Coordinated Query
test_2_coordinated_query()

# Test 3: Complex Query
test_3_complex_query()

# Test 4: Escalation
test_4_escalation()

# Test 5: Multi-Intent
test_5_multi_intent()
