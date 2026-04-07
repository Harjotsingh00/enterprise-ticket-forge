from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any
from enum import Enum

class TicketCategory(str, Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    FEATURE_REQUEST = "feature_request"
    URGENT = "urgent"

class Ticket(BaseModel):
    ticket_id: str
    subject: str
    description: str
    category: Optional[TicketCategory] = None
    status: str = "open"

class Action(BaseModel):
    action_type: Literal["categorize", "lookup_kb", "draft_reply", "resolve"]
    ticket_id: str
    category: Optional[TicketCategory] = None
    reply_text: Optional[str] = None

class Observation(BaseModel):
    current_ticket: Ticket
    available_knowledge: List[str]
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)

class State(BaseModel):
    current_task: str
    episode_step: int
    total_reward: float