import os
import sys
import json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "server"))

from openai import OpenAI
from enterprise_ticket_forg_environment import EnterpriseTicketForgEnvironment
from models import Action

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-7B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN", "")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

def get_llm_action(obs, task):
    prompt = f"""You are resolving a customer support ticket.
Ticket: {obs.current_ticket.subject}
Description: {obs.current_ticket.description}
Task difficulty: {task}

Respond with a JSON object with these exact fields:
{{"action_type": "resolve", "ticket_id": "{obs.current_ticket.ticket_id}", "category": "technical", "resolution": "your resolution here"}}
Only output JSON, nothing else."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
            temperature=0.0
        )
        text = response.choices[0].message.content.strip()
        data = json.loads(text)
        return Action(
            action_type=data.get("action_type", "resolve"),
            ticket_id=data.get("ticket_id", obs.current_ticket.ticket_id),
            category=data.get("category", "technical"),
            resolution=data.get("resolution", "Issue resolved.")
        )
    except Exception:
        return Action(
            action_type="resolve",
            ticket_id=obs.current_ticket.ticket_id,
            category="technical",
            resolution="Default resolution applied."
        )

def run_task(task):
    env = EnterpriseTicketForgEnvironment()
    total_reward = 0.0
    num_episodes = 3

    print(f"[START] task={task} episodes={num_episodes}")

    for episode in range(num_episodes):
        obs = env.reset()
        done = False
        step = 0
        episode_reward = 0.0

        while not done and step < 10:
            action = get_llm_action(obs, task)
            obs, reward, done, info = env.step(action)
            episode_reward += reward
            step += 1
            print(f"[STEP] task={task} episode={episode+1} step={step} reward={reward:.4f} done={done}")

        total_reward += episode_reward

    avg_score = total_reward / num_episodes
    print(f"[END] task={task} avg_score={avg_score:.4f} total_reward={total_reward:.4f}")
    return avg_score

if __name__ == "__main__":
    results = {}
    for task in ["easy", "medium", "hard"]:
        score = run_task(task)
        results[task] = score

    print("\n[SUMMARY]")
    for task, score in results.items():
        print(f"  {task}: {score:.4f}")