#!/usr/bin/env python3
"""Personal Assistant Orchestrator Demo

This demonstrates how a fine-tuned LLM acts as the "brain" of an assistant,
parsing natural language into structured function calls that can be executed.
"""

import json
import requests
from datetime import datetime, timedelta

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "personal-assistant"


def call_model(prompt: str) -> str:
    """Call the fine-tuned model via Ollama API"""
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["response"]


def parse_function_call(response: str) -> dict | None:
    """Parse the model's JSON response into a function call"""
    try:
        # Clean up the response (remove any trailing whitespace/newlines)
        cleaned = response.strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


# Mock function implementations
def create_event(title: str, date: str, time: str = None, attendee: str = None):
    """Mock: Create a calendar event"""
    print(f"  📅 Creating event: '{title}'")
    print(f"     Date: {date}")
    if time:
        print(f"     Time: {time}")
    if attendee:
        print(f"     Attendee: {attendee}")
    return {"status": "success", "event_id": "evt_12345"}


def get_events(date: str = None, date_range: str = None):
    """Mock: Get calendar events for a date"""
    target = date or date_range or "today"
    print(f"  📅 Fetching events for: {target}")
    # Return mock events
    return {
        "events": [
            {"title": "Team standup", "time": "9:00am"},
            {"title": "Lunch with Sarah", "time": "12:30pm"},
            {"title": "Project review", "time": "3:00pm"},
        ]
    }


def delete_event(title: str = None, time: str = None, date: str = None, attendee: str = None):
    """Mock: Delete a calendar event"""
    print(f"  🗑️  Deleting event:")
    if title:
        print(f"     Title: {title}")
    if time:
        print(f"     Time: {time}")
    if date:
        print(f"     Date: {date}")
    if attendee:
        print(f"     Attendee: {attendee}")
    return {"status": "success", "deleted": True}


def send_email(to: str, subject: str, body: str):
    """Mock: Send an email"""
    print(f"  ✉️  Sending email:")
    print(f"     To: {to}")
    print(f"     Subject: {subject}")
    print(f"     Body: {body[:50]}...")
    return {"status": "success", "message_id": "msg_67890"}


def get_emails(filter: str = "all"):
    """Mock: Get emails from inbox"""
    print(f"  📬 Fetching emails (filter: {filter})")
    return {
        "emails": [
            {"from": "boss@company.com", "subject": "Q4 Planning", "unread": True},
            {"from": "mom@email.com", "subject": "Dinner Sunday?", "unread": True},
            {"from": "newsletter@tech.com", "subject": "Weekly Digest", "unread": False},
        ]
    }


def search_emails(query: str = None, **kwargs):
    """Mock: Search emails"""
    from_addr = kwargs.get("from")
    date_range = kwargs.get("date_range")

    print(f"  🔍 Searching emails:")
    if from_addr:
        print(f"     From: {from_addr}")
    if query:
        print(f"     Query: {query}")
    if date_range:
        print(f"     Date range: {date_range}")
    return {
        "results": [
            {"from": from_addr or "someone@email.com", "subject": query or "Result", "date": "2024-01-15"},
        ]
    }


# Function dispatcher
FUNCTIONS = {
    "create_event": create_event,
    "get_events": get_events,
    "delete_event": delete_event,
    "send_email": send_email,
    "get_emails": get_emails,
    "search_emails": search_emails,
}


def execute_function(func_call: dict) -> dict:
    """Execute the function specified in the model's response"""
    func_name = func_call.get("function")
    params = func_call.get("parameters", {})

    if func_name not in FUNCTIONS:
        return {"error": f"Unknown function: {func_name}"}

    return FUNCTIONS[func_name](**params)


def main():
    print("=" * 60)
    print("Personal Assistant Demo")
    print("=" * 60)
    print("This demo shows how your fine-tuned model acts as an AI brain,")
    print("converting natural language to structured function calls.")
    print("\nType 'quit' to exit, 'examples' to see sample commands.")
    print("-" * 60)

    examples = [
        "Schedule a meeting with John tomorrow at 2pm",
        "What's on my calendar today?",
        "Send an email to Sarah about the project update",
        "Find emails from Mom last week",
        "Cancel my 3pm meeting",
        "Check my inbox",
    ]

    while True:
        print()
        user_input = input("You: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "examples":
            print("\nExample commands you can try:")
            for i, ex in enumerate(examples, 1):
                print(f"  {i}. {ex}")
            continue

        # Call the fine-tuned model
        print("\n[Calling model...]")
        try:
            response = call_model(user_input)
            print(f"[Model response]: {response}")
        except requests.exceptions.RequestException as e:
            print(f"[Error calling Ollama]: {e}")
            print("Make sure Ollama is running and the model is loaded.")
            continue

        # Parse the response
        func_call = parse_function_call(response)

        if func_call is None:
            print("[Could not parse response as JSON]")
            continue

        # Execute the function
        print(f"\n[Executing function: {func_call.get('function')}]")
        result = execute_function(func_call)

        print(f"\n[Result]: {json.dumps(result, indent=2)}")


if __name__ == "__main__":
    main()
