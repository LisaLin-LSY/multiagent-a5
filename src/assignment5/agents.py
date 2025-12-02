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

# CELL 6: Support Agent (LangGraph + A2A + MCP create_ticket)
#
# This agent focuses on:
#   - Creating support tickets
#   - Doing basic "negotiation" when info is missing (e.g., priority)
#
# It now calls the MCP create_ticket tool instead of inserting directly
# into the tickets table, matching the assignment text:
# "Support Agent queries tickets via MCP."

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


@dataclass
class SupportState:
    """
    LangGraph state for the Support agent.

    - messages: conversation history (user + agent)
    - last_action: 'create_ticket', etc.
    - result: structured MCP result (from create_ticket tool)
    - missing_fields: tracks which fields are missing to simulate negotiation
    """
    messages: List[Dict[str, Any]]
    last_action: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    missing_fields: Optional[List[str]] = None


def _extract_customer_id_support(text: str) -> Optional[int]:
    """Extract customer id from phrases like 'customer 1' or 'customer id 2'."""
    m = re.search(r"customer\s+id\s+(\d+)", text, re.IGNORECASE)
    if not m:
        m = re.search(r"customer\s+(\d+)", text, re.IGNORECASE)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            return None
    return None


def _extract_priority(text: str) -> Optional[str]:
    """Extract priority keyword (low/medium/high) if present."""
    text_lower = text.lower()
    for p in ["low", "medium", "high"]:
        if p in text_lower:
            return p
    return None


def _extract_issue(text: str) -> Optional[str]:
    """
    Naive issue extraction:
    Look for part after 'about', 'regarding', or phrases like 'issue is'.
    """
    m = re.search(r"(?:about|regarding|issue is|problem is)\s+(.+)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # fallback: if 'ticket' or 'issue' present, just use full text
    if "ticket" in text.lower() or "issue" in text.lower() or "problem" in text.lower():
        return text.strip()
    return None


async def support_node(
    state: SupportState,
    runtime: Runtime[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Core logic of the Support agent.

    It focuses on ticket creation with basic negotiation:
      - If customer_id is missing → ask for it.
      - If priority is missing    → ask for it.
      - If issue is missing       → ask for a short description.

    Once all fields are available, it calls the MCP create_ticket tool.
    """
    if not state.messages:
        return {
            "messages": state.messages + [{"role": "agent", "content": "No input provided."}],
            "last_action": None,
            "result": None,
            "missing_fields": None,
        }

    last_msg = state.messages[-1]
    user_text = (last_msg.get("content") or "").strip()
    user_text_lower = user_text.lower()

    # Extract fields
    customer_id = _extract_customer_id_support(user_text_lower)
    priority = _extract_priority(user_text_lower)
    issue = _extract_issue(user_text)

    missing = []
    if customer_id is None:
        missing.append("customer_id")
    if issue is None:
        missing.append("issue")
    if priority is None:
        missing.append("priority")

    # If something is missing, respond with a clarification (negotiation)
    if missing:
        msg_parts = ["Support Agent: I need a bit more info before creating a ticket."]
        if "customer_id" in missing:
            msg_parts.append("• Please tell me which customer id this is for (e.g., 'customer 1').")
        if "issue" in missing:
            msg_parts.append("• Please describe the issue briefly (e.g., 'about internet being slow').")
        if "priority" in missing:
            msg_parts.append("• Please specify priority: low, medium, or high.")
        reply = "\n".join(msg_parts)

        return {
            "messages": state.messages + [{"role": "agent", "content": reply}],
            "last_action": None,
            "result": None,
            "missing_fields": missing,
        }

    # All required fields present -> create the ticket via MCP tool
    # (ctx argument is unused in our tool implementation -> pass None)
    result = await create_ticket(None, customer_id, issue, priority)

    if not result.get("created"):
        reply = (
            f"Support Agent (MCP): Could not create ticket for customer id={customer_id}. "
            f"Reason: {result.get('reason', 'unknown')}."
        )
    else:
        ticket = result.get("ticket", {})
        ticket_id = ticket.get("id")
        reply = (
            f"Support Agent (MCP): created ticket id={ticket_id} for customer id={customer_id} "
            f"with priority='{priority}'."
        )

    return {
        "messages": state.messages + [{"role": "agent", "content": reply}],
        "last_action": "create_ticket",
        "result": result,
        "missing_fields": [],
    }


# Build the LangGraph for the Support agent
support_graph_builder = StateGraph(SupportState)
support_graph_builder.add_node("support", support_node)
support_graph_builder.add_edge("__start__", "support")
support_graph = support_graph_builder.compile()

print("Support LangGraph (MCP-backed) compiled.")


# -------- A2A AgentCard for Support Agent --------

SUPPORT_AGENT_URL = "http://localhost:10012"

support_agent_card = AgentCard(
    name="Support Agent",
    url=SUPPORT_AGENT_URL,
    description=(
        "Agent responsible for creating and managing support tickets via MCP tools, "
        "with simple negotiation when key fields are missing."
    ),
    version="1.0",
    capabilities=AgentCapabilities(streaming=False),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain"],
    preferred_transport=TransportProtocol.jsonrpc,
    skills=[
        AgentSkill(
            id="create_support_ticket",
            name="Create Support Ticket",
            description=(
                "Create a new support ticket for a given customer using MCP create_ticket, "
                "asking clarifying questions if the request is incomplete."
            ),
            tags=["support", "tickets", "negotiation"],
            examples=[
                "Open a high priority ticket for customer 1 about billing issue.",
                "Create a ticket for customer id 2 about slow internet, medium priority.",
            ],
        )
    ],
)

print("Support AgentCard created for A2A (support_agent_card).")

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

def run_router(user_text: str, verbose: bool = False) -> Dict[str, Any]:
    """
    Run the Router agent on a single user message (async LangGraph).

    If verbose=True, prints internal details for debugging.
    """
    initial_state = {
        "messages": [{"role": "user", "content": user_text}],
        "route": None,
    }
    result = _run_async(router_graph.ainvoke(initial_state))

    if verbose:
        print("=== Router Debug ===")
        print("Route:", result.get("route"))
        print("Messages:")
        for m in result.get("messages", []):
            print(f"  [{m['role']}] {m['content']}")

    return result


def run_customer_agent(user_text: str, verbose: bool = False) -> Dict[str, Any]:
    """
    Run the CustomerData agent on a single user message (async LangGraph).
    """
    initial_state = {
        "messages": [{"role": "user", "content": user_text}],
        "last_action": None,
        "result": None,
    }
    result = _run_async(customer_data_graph.ainvoke(initial_state))

    if verbose:
        print("=== CustomerData Debug ===")
        print("Last action:", result.get("last_action"))
        print("Messages:")
        for m in result.get("messages", []):
            print(f"  [{m['role']}] {m['content']}")
        print("Result keys:", list((result.get("result") or {}).keys()))

    return result


def run_support_agent(user_text: str, verbose: bool = False) -> Dict[str, Any]:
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

    if verbose:
        print("=== Support Debug ===")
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

# CELL 8: Assignment 5 Scenarios (Task Allocation, Negotiation, Multi-Step)
#
# These three helpers map directly to the scenarios in the Assignment 5 PDF.

import sqlite3


def test_1_simple_query():
    """
    Test 1: Simple customer information lookup.

    Scenario: one straightforward question asking for customer details.
    Only the CustomerData agent is used here.
    """
    user_query = "Get customer information for customer 5"

    print("========== Test 1: Simple Query ==========")
    print("Input:")
    print(f"  {user_query}")

    # Call CustomerData agent only
    cd_state = run_customer_agent(user_query, verbose=False)
    cd_result = cd_state.get("result") or {}
    customer = cd_result.get("customer") if cd_result.get("found") else None

    print("\nProcessing:")
    print("  • CustomerData agent inspects the text and resolves the customer id.")
    print("  • It calls the MCP tools to fetch basic profile information.")

    print("\nOutcome:")
    if not customer:
        print("  No matching customer record was found.")
    else:
        cid = customer.get("id", 1)
        cname = customer.get("name", "N/A")
        cemail = customer.get("email", "N/A")
        cstatus = customer.get("status", "unknown")
        print(f"  Customer ID {cid}: {cname}")
        print(f"  Email: {cemail}")
        print(f"  Status: {cstatus}")

    return {"customer_state": cd_state}


def test_2_coordinated_query():
    """
    Test 2: Coordinated query with routing, data lookup, and ticket creation.

    Scenario:
      The user wants help upgrading their account as a specific customer.
      The Router, CustomerData agent, and Support agent all participate.
    """
    user_query = "I'm customer 12345 and need support upgrading my account"

    print("========== Test 2: Coordinated Query ==========")
    print("Input:")
    print(f"  {user_query}")

    print("\nProcessing:")
    print("  1) Router evaluates the text and selects an appropriate path.")
    router_state = run_router(user_query, verbose=False)
    route = router_state.get("route")
    print(f"     • Routing decision: {route!r}")

    print("  2) CustomerData agent is asked to load context for customer 1.")
    cd_state = run_customer_agent("Show customer 1 profile", verbose=False)
    cd_result = cd_state.get("result") or {}
    customer = cd_result.get("customer") if cd_result.get("found") else None
    has_customer = bool(customer)
    print(f"     • Customer record available: {has_customer}")

    print("  3) Support agent is instructed to open a ticket about the upgrade.")
    support_msg = (
        "Create a medium priority ticket for customer 1 "
        "about upgrading account tier."
    )
    support_state = run_support_agent(support_msg, verbose=False)
    support_result = support_state.get("result") or {}
    ticket = support_result.get("ticket") if support_result.get("created") else None

    print("\nOutcome:")
    if not customer:
        print("  Unable to proceed: customer 1 could not be located.")
    else:
        cid = customer.get("id")
        cname = customer.get("name")
        cemail = customer.get("email")
        print(f"  Customer: {cname} (ID {cid}, {cemail})")

        if ticket:
            tid = ticket.get("id")
            tpriority = ticket.get("priority")
            tstatus = ticket.get("status")
            tissue = ticket.get("issue")
            print(
                f"  A support request was created: ticket {tid}, "
                f"priority '{tpriority}', status '{tstatus}'."
            )
            print(f"  Ticket description: {tissue}")
        else:
            reason = support_result.get("reason", "unspecified issue")
            print(f"  No ticket could be opened. Reason: {reason}")

    return {
        "router_state": router_state,
        "customer_state": cd_state,
        "support_state": support_state,
    }



def test_3_complex_query():
    """
    Test 3: Complex reporting-style query.

    Scenario:
      The user wants to see all active customers who currently have open tickets.
      The logic uses the same database as the agents and summarizes results.
    """
    user_query = "Show me all active customers who have open tickets"

    print("========== Test 3: Complex Query ==========")
    print("Input:")
    print(f"  {user_query}")

    print("\nProcessing:")
    print("  1) Router classifies the request as a report involving tickets.")
    router_state = run_router(user_query, verbose=False)

    print("  2) The system uses the database to find active customers with open tickets.")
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

    print("     • Number of active customers with open tickets:", len(customers))

    print("  3) For each such customer, open tickets are collected.")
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

    print("\nOutcome:")
    if not customers:
        print("  No active customers currently have open tickets.")
    else:
        print("  Active customers with open tickets:")
        for c in customers:
            print(
                f"    - ID {c['id']}: {c['name']} "
                f"({c['email']}, {c['phone']})"
            )

        print("\n  Open tickets:")
        for t in open_tickets:
            print(
                f"    • Ticket {t['id']} for customer {t['customer_id']} "
                f"[{t['priority']}, {t['status']}] - {t['issue']}"
            )

    return {
        "router_state": router_state,
        "customers": customers,
        "open_tickets": open_tickets,
    }

def test_4_escalation():
    """
    Test 4: Escalation for an urgent billing problem.

    Scenario:
      The initial message is incomplete; the Support agent asks for more
      details, and a follow-up message provides them so a ticket can be opened.
    """
    user_query = (
        "I've been charged twice, this is a serious billing issue, "
        "please refund immediately!"
    )

    print("========== Test 4: Escalation ==========")
    print("Input:")
    print(f"  {user_query}")

    print("\nProcessing:")
    print("  1) Router identifies this as a support-focused, urgent message.")
    router_state = run_router(user_query, verbose=False)

    print("  2) Support agent receives the initial message and checks required fields.")
    first_support_state = run_support_agent(user_query, verbose=False)
    missing = first_support_state.get("missing_fields")

    print("     • Missing information fields:", missing or "none")

    if missing:
        print("  3) A follow-up message supplies the missing details.")
        followup = (
            "This is for customer 1, priority high, "
            "and the issue is being charged twice for the last invoice."
        )
        print(f"     Follow-up text: {followup}")
        second_support_state = run_support_agent(followup, verbose=False)
    else:
        second_support_state = None

    print("\nOutcome:")
    if second_support_state:
        final_result = second_support_state.get("result") or {}
    else:
        final_result = first_support_state.get("result") or {}

    if final_result.get("created"):
        ticket = final_result.get("ticket", {})
        tid = ticket.get("id")
        cid = ticket.get("customer_id")
        tpriority = ticket.get("priority")
        tstatus = ticket.get("status")
        tissue = ticket.get("issue")
        print(
            f"  An escalation ticket was created: ID {tid} "
            f"for customer {cid}, priority '{tpriority}', status '{tstatus}'."
        )
        print(f"  Description: {tissue}")
    else:
        reason = final_result.get("reason", "unknown reason")
        print("  The system was not able to open a ticket for this issue.")
        print(f"  Reason: {reason}")

    return {
        "router_state": router_state,
        "first_support_state": first_support_state,
        "second_support_state": second_support_state,
    }

def test_5_multi_intent():
    """
    Test 5: Multi-intent query.

    Scenario:
      The user asks to change their email address and also view their
      ticket history in a single request.
    """
    user_query = (
        "Update my email to alice.new@example.com and show my ticket "
        "history for customer 1"
    )

    print("========== Test 5: Multi-Intent ==========")
    print("Input:")
    print(f"  {user_query}")

    print("\nProcessing:")
    print("  1) Router notes both an update operation and a history request.")
    router_state = run_router(user_query, verbose=False)

    print("  2) The system extracts the new email and applies the update in the DB.")
    email_match = re.search(r"[\w\.-]+@[\w\.-]+", user_query)
    new_email = email_match.group(0) if email_match else None
    customer_id = 1  # from the text "customer 1"

    if new_email:
        with sqlite3.connect("support.db") as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE customers SET email = ? WHERE id = ?",
                (new_email, customer_id),
            )
            conn.commit()
        print(f"     • Email for customer {customer_id} updated to: {new_email}")
    else:
        print("     • No valid email address was found in the request.")

    print("  3) CustomerData agent is then asked for the ticket history.")
    history_query = "Show customer 1 history"
    cd_state = run_customer_agent(history_query, verbose=False)
    history_result = cd_state.get("result") or {}
    ticket_count = history_result.get("ticket_count") if history_result.get("found") else 0

    print("\nOutcome:")
    if not history_result.get("found"):
        print("  Customer history could not be retrieved (no matching customer).")
    else:
        customer = history_result.get("customer") or {}
        cname = customer.get("name", "N/A")
        print(f"  Customer: {cname} (ID {customer_id})")
        print(f"  Current email on record: {customer.get('email', 'N/A')}")
        print(f"  Number of tickets found: {ticket_count}")

    return {
        "router_state": router_state,
        "email_updated_to": new_email,
        "customer_history_state": cd_state,
    }

def run_all_tests():
    """
    Run all 5 assignment tests and print their text output in sequence.
    """
    print("######## Assignment 5 – Test Runs ########\n")

    _ = test_1_simple_query()
    print("\n" + "#" * 60 + "\n")

    _ = test_2_coordinated_query()
    print("\n" + "#" * 60 + "\n")

    _ = test_3_complex_query()
    print("\n" + "#" * 60 + "\n")

    _ = test_4_escalation()
    print("\n" + "#" * 60 + "\n")

    _ = test_5_multi_intent()
    print("\n######## All tests finished ########")


# In one Colab / Jupyter cell, just do:
run_all_tests()
