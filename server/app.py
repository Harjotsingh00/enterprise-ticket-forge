import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from server.models import Action, Observation, State, Ticket, TicketCategory
from server.enterprise_ticket_forg_environment import EnterpriseTicketForgEnvironment

from typing import dict 

app = FastAPI(title="Enterprise Ticket Forge")

env = EnterpriseTicketForgEnvironment()

@app.get("/reset")
def reset():
    return env.reset().model_dump()

@app.post("/step")
def step(action_dict: dict):
    action = Action(**action_dict)
    obs, reward, done, info = env.step(action)
    return {
        "observation": obs.model_dump(),
        "reward": reward,
        "done": done,
        "info": info
    }

@app.get("/state")
def state():
    return env.state().model_dump()

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/metadata")
def metadata():
    return {
        "name": "EnterpriseTicketForge",
        "description": "Enterprise customer support ticket resolution simulator for SaaS support automation.",
        "version": "0.1.0",
        "author": "harjotsinghpb00"
    }

@app.get("/schema")
def schema():
    return {
        "action": {
            "type": "object",
            "properties": {
                "response": {"type": "string"},
                "resolution_status": {"type": "string", "enum": ["resolved", "escalated", "pending"]},
                "priority": {"type": "string", "enum": ["low", "medium", "high", "critical"]}
            },
            "required": ["response", "resolution_status", "priority"]
        },
        "observation": {
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string"},
                "category": {"type": "string"},
                "description": {"type": "string"},
                "priority": {"type": "string"},
                "customer_tier": {"type": "string"}
            }
        },
        "state": {
            "type": "object",
            "properties": {
                "current_task": {"type": "string"},
                "steps_taken": {"type": "integer"},
                "current_score": {"type": "number"},
                "done": {"type": "boolean"}
            }
        }
    }

@app.post("/mcp")
def mcp(request: dict):
    return {
        "jsonrpc": "2.0",
        "id": request.get("id", 1),
        "result": {
            "name": "EnterpriseTicketForge",
            "description": "Enterprise support ticket resolution environment",
            "tools": ["reset", "step", "state"]
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)