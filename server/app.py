import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from server.models import Action, Observation, State, Ticket, TicketCategory
from server.enterprise_ticket_forg_environment import EnterpriseTicketForgEnvironment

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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)