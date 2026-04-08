import random
import json
import re

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server.models import Action, Observation, State, Ticket, TicketCategory

from typing import Tuple, Dict, Any, List, Optional

class EnterpriseTicketForgEnvironment:
    def __init__(self):
        self.reset()

    def reset(self) -> Observation:
        self.current_task = random.choice(["easy", "medium", "hard"])
        self.episode_step = 0
        self.total_reward = 0.0

        if self.current_task == "easy":
            ticket = Ticket(
                ticket_id="TKT001",
                subject="Cannot reset my password",
                description="I am unable to login to my account",
            )
        elif self.current_task == "medium":
            ticket = Ticket(
                ticket_id="TKT002",
                subject="Refund not processed",
                description="I cancelled subscription but was charged",
            )
        else:
            ticket = Ticket(
                ticket_id="TKT003",
                subject="Payment failed but money deducted",
                description="Transaction failed on website but amount deducted from bank",
            )

        self.current_ticket = ticket
        self.knowledge_base = [
            "Password reset: Use the official reset link",
            "Refund policy: Allowed only within 7 days for technical issues",
            "Payment failure: Check transaction ID and contact bank if needed"
        ]

        return Observation(
            current_ticket=self.current_ticket,
            available_knowledge=self.knowledge_base,
            reward=0.0,
            done=False,
            info={"task": self.current_task, "message": "New ticket received"}
        )

    def step(self, action: Action) -> Tuple[Observation, float, bool, Dict[str, Any]]:
        self.episode_step += 1
        reward = 0.0
        done = False
        info = {"feedback": ""}

        if action.action_type == "categorize" and self.current_task == "easy":
            if action.category == TicketCategory.TECHNICAL:
                reward = 0.35
                info["feedback"] = "Correct categorization"
            else:
                reward = -0.1
        elif action.action_type == "lookup_kb":
            reward = 0.20
            info["feedback"] = "KB lookup - good progress"
        elif action.action_type == "draft_reply":
            reward = 0.25
            info["feedback"] = "Reply drafted"
        elif action.action_type == "resolve":
            reward = 0.40
            done = True
            info["feedback"] = "Ticket resolved"

        # Penalty for too many steps
        if self.episode_step > 10:
            reward -= 0.08

        self.total_reward += reward

        obs = Observation(
            current_ticket=self.current_ticket,
            available_knowledge=self.knowledge_base,
            reward=reward,
            done=done,
            info=info
        )
        return obs, reward, done, info

    def state(self) -> State:
        return State(
            current_task=self.current_task,
            episode_step=self.episode_step,
            total_reward=self.total_reward
        )