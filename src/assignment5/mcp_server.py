# CELL 2: Define MCP server exposing database tools via FastMCP
#
# This matches the Assignment 5 requirements:
# - MCP server
# - Tools: get_customer, list_customers, update_customer, create_ticket, get_customer_history
#
# We'll handle actually *running* the server (mcp.run(...)) in STEP 3.

import sqlite3
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from mcp.server.fastmcp import FastMCP, Context

DB_PATH = "support.db"

# Create MCP server instance (can later be run with transport="sse" or "stdio")
mcp = FastMCP("support-db-mcp")


def _get_connection() -> sqlite3.Connection:
    """Open SQLite connection with Row factory."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


class CustomerUpdate(BaseModel):
    """Fields that can be updated for a customer."""
    name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    status: Optional[str] = None


@mcp.tool()
async def get_customer(ctx: Context, customer_id: int) -> Dict[str, Any]:
    """
    1) get_customer(customer_id) - uses customers.id
    Return one customer row (or found=False).
    """
    with _get_connection() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM customers WHERE id = ?", (customer_id,))
        row = cur.fetchone()

    if not row:
        return {"found": False, "customer": None}

    return {"found": True, "customer": dict(row)}


@mcp.tool()
async def list_customers(
    ctx: Context,
    status: str = "active",
    limit: int = 10,
) -> Dict[str, Any]:
    """
    2) list_customers(status, limit) - uses customers.status
    Return customers filtered by status, up to 'limit' rows.
    """
    with _get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT * FROM customers
            WHERE status = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (status, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]

    return {
        "status": status,
        "count": len(rows),
        "customers": rows,
    }


@mcp.tool()
async def update_customer(
    ctx: Context,
    customer_id: int,
    data: CustomerUpdate,
) -> Dict[str, Any]:
    """
    3) update_customer(customer_id, data) - uses customers fields
    Only non-null fields in `data` are updated.
    """
    updates: List[str] = []
    values: List[Any] = []

    for field, value in data.dict(exclude_none=True).items():
        updates.append(f"{field} = ?")
        values.append(value)

    if not updates:
        return {"updated": False, "reason": "No fields provided"}

    values.append(customer_id)

    with _get_connection() as conn:
        cur = conn.cursor()
        cur.execute(
            f"UPDATE customers SET {', '.join(updates)} WHERE id = ?",
            tuple(values),
        )
        conn.commit()

        if cur.rowcount == 0:
            return {"updated": False, "reason": "Customer not found"}

        cur.execute("SELECT * FROM customers WHERE id = ?", (customer_id,))
        row = cur.fetchone()

    return {"updated": True, "customer": dict(row)}


@mcp.tool()
async def create_ticket(
    ctx: Context,
    customer_id: int,
    issue: str,
    priority: str = "medium",
) -> Dict[str, Any]:
    """
    4) create_ticket(customer_id, issue, priority) - uses tickets fields
    Creates a new support ticket.
    """
    if priority not in ("low", "medium", "high"):
        return {"created": False, "reason": "Invalid priority"}

    with _get_connection() as conn:
        cur = conn.cursor()

        # Ensure customer exists
        cur.execute("SELECT id FROM customers WHERE id = ?", (customer_id,))
        if not cur.fetchone():
            return {"created": False, "reason": "Customer not found"}

        cur.execute(
            """
            INSERT INTO tickets (customer_id, issue, status, priority)
            VALUES (?, ?, 'open', ?)
            """,
            (customer_id, issue, priority),
        )
        conn.commit()
        ticket_id = cur.lastrowid

        cur.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,))
        ticket_row = cur.fetchone()

    return {"created": True, "ticket": dict(ticket_row)}


@mcp.tool()
async def get_customer_history(
    ctx: Context,
    customer_id: int,
) -> Dict[str, Any]:
    """
    5) get_customer_history(customer_id) - uses tickets.customer_id
    Returns the customer plus all their tickets.
    """
    with _get_connection() as conn:
        cur = conn.cursor()

        cur.execute("SELECT * FROM customers WHERE id = ?", (customer_id,))
        customer_row = cur.fetchone()
        if not customer_row:
            return {"found": False, "reason": "Customer not found"}

        cur.execute(
            """
            SELECT * FROM tickets
            WHERE customer_id = ?
            ORDER BY created_at DESC
            """,
            (customer_id,),
        )
        tickets = [dict(r) for r in cur.fetchall()]

    return {
        "found": True,
        "customer": dict(customer_row),
        "ticket_count": len(tickets),
        "tickets": tickets,
    }

print("MCP server 'support-db-mcp' defined with 5 tools.")
# CELL 3: Define MCP server entrypoint (stdio transport)
#
# This uses FastMCP's built-in .run() method, which starts a stdio-based
# MCP server compatible with MCP Inspector (Transport Type = STDIO).
#
# In a standalone script, you would do:
#   if __name__ == "__main__":
#       mcp.run()
#
# Here we define a helper so the file is reusable.

def run_mcp_stdio() -> None:
    mcp.run(transport="stdio")

def run_mcp_http(host: str = "0.0.0.0", port: int = 7000) -> None:
    mcp.run(transport="sse", host=host, port=port)

if __name__ == "__main__":
    run_mcp_stdio()
