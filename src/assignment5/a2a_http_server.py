# CELL 10: Minimal A2A HTTP server for Router, CustomerData, and Support agents
#
# This exposes:
#   - /.well-known/agent-card.json (per agent)
#   - /tasks endpoints that accept a simple A2A-style Task (with 'input' text)
#
# This is *not* required to run inside Colab, but shows how each agent
# can be served as an independent A2A HTTP service as per the TA email.

from typing import Any, Dict, List
from fastapi import FastAPI
from pydantic import BaseModel

a2a_app = FastAPI(title="Assignment 5 A2A Agents")


def _agent_card_to_json(card: Any) -> Dict[str, Any]:
    """
    Helper to serialize an AgentCard regardless of pydantic version.
    """
    if hasattr(card, "model_dump"):
        return card.model_dump()
    if hasattr(card, "dict"):
        return card.dict()
    return card.__dict__


class TaskRequest(BaseModel):
    input: str


class RouterTaskResponse(BaseModel):
    route: str
    messages: List[Dict[str, Any]]


class CustomerTaskResponse(BaseModel):
    last_action: str
    result: Dict[str, Any]
    messages: List[Dict[str, Any]]


class SupportTaskResponse(BaseModel):
    last_action: str
    result: Dict[str, Any]
    missing_fields: List[str]
    messages: List[Dict[str, Any]]


# -------- Router Agent HTTP endpoints --------

@a2a_app.get("/router/.well-known/agent-card.json")
def router_agent_card_http():
    """
    A2A discovery endpoint for Router Agent.
    """
    return _agent_card_to_json(router_agent_card)


@a2a_app.post("/router/tasks", response_model=RouterTaskResponse)
async def router_tasks(req: TaskRequest):
    """
    A2A-like /tasks endpoint for Router Agent.
    Accepts a single text input and returns the route + messages.
    """
    state = await router_graph.ainvoke(
        {"messages": [{"role": "user", "content": req.input}], "route": None}
    )
    return RouterTaskResponse(route=state["route"], messages=state["messages"])


# -------- CustomerData Agent HTTP endpoints --------

@a2a_app.get("/customer/.well-known/agent-card.json")
def customer_agent_card_http():
    """
    A2A discovery endpoint for CustomerData Agent.
    """
    return _agent_card_to_json(customer_agent_card)


@a2a_app.post("/customer/tasks", response_model=CustomerTaskResponse)
async def customer_tasks(req: TaskRequest):
    """
    A2A-like /tasks endpoint for CustomerData Agent.
    """
    state = await customer_data_graph.ainvoke(
        {
            "messages": [{"role": "user", "content": req.input}],
            "last_action": None,
            "result": None,
        }
    )
    return CustomerTaskResponse(
        last_action=state.get("last_action") or "",
        result=state.get("result") or {},
        messages=state.get("messages") or [],
    )


# -------- Support Agent HTTP endpoints --------

@a2a_app.get("/support/.well-known/agent-card.json")
def support_agent_card_http():
    """
    A2A discovery endpoint for Support Agent.
    """
    return _agent_card_to_json(support_agent_card)


@a2a_app.post("/support/tasks", response_model=SupportTaskResponse)
async def support_tasks(req: TaskRequest):
    """
    A2A-like /tasks endpoint for Support Agent.
    """
    state = await support_graph.ainvoke(
        {
            "messages": [{"role": "user", "content": req.input}],
            "last_action": None,
            "result": None,
            "missing_fields": None,
        }
    )
    return SupportTaskResponse(
        last_action=state.get("last_action") or "",
        result=state.get("result") or {},
        missing_fields=state.get("missing_fields") or [],
        messages=state.get("messages") or [],
    )


def run_a2a_http_server(host: str = "0.0.0.0", port: int = 8000):
    """
    Convenience helper to run the A2A HTTP server using Uvicorn.

    Usage (outside Colab, e.g., in a script):
        from this_module import run_a2a_http_server
        if __name__ == "__main__":
            run_a2a_http_server()

    This will make agent-card + /tasks endpoints available for all three agents.
    """
    import uvicorn
    uvicorn.run(a2a_app, host=host, port=port)


print("A2A HTTP server defined: use run_a2a_http_server() to expose all agents over HTTP.")

# REDEFINE run_a2a_http_server TO WORK IN COLAB / JUPYTER

import uvicorn
import asyncio

async def _serve_a2a(host: str = "0.0.0.0", port: int = 8000):
    """
    Internal async runner for the A2A HTTP server.
    """
    config = uvicorn.Config(a2a_app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


import uvicorn

def run_a2a_http_server(host: str = "0.0.0.0", port: int = 8000) -> None:
    uvicorn.run("src.assignment5.a2a_http_server:app", host=host, port=port, reload=False)
