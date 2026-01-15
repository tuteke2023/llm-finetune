#!/usr/bin/env python3
"""Generate training data for function calling fine-tuning"""

import json
import random

# Contact names for variety
CONTACTS = ["John", "Sarah", "Mom", "Dad", "Boss", "Mike", "Lisa", "Dr. Smith",
            "Alex", "Emma", "David", "Rachel", "Tom", "Jennifer", "Chris"]

# Time expressions
TIMES = ["9am", "10am", "11am", "12pm", "1pm", "2pm", "3pm", "4pm", "5pm", "6pm",
         "9:30am", "10:30am", "2:30pm", "3:30pm", "morning", "afternoon", "evening"]

# Date expressions
DATES = ["today", "tomorrow", "next Monday", "next Tuesday", "next Wednesday",
         "next Thursday", "next Friday", "this weekend", "next week", "Monday",
         "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Meeting topics
TOPICS = ["project review", "weekly sync", "budget discussion", "planning session",
          "team meeting", "one-on-one", "quarterly review", "brainstorming",
          "client call", "interview", "training", "demo", "presentation", "lunch"]

# Email subjects
EMAIL_SUBJECTS = ["project update", "meeting notes", "quick question", "follow up",
                  "report", "schedule", "reminder", "thank you", "request",
                  "feedback", "proposal", "introduction", "invitation"]

def generate_training_data():
    examples = []

    # ============ CREATE_EVENT ============
    create_event_templates = [
        ("Schedule a meeting with {contact} {date} at {time}", "create_event"),
        ("Set up a {topic} with {contact} for {date} at {time}", "create_event"),
        ("Book a meeting with {contact} on {date} at {time} for {topic}", "create_event"),
        ("Create a calendar event with {contact} {date} at {time}", "create_event"),
        ("Add a {topic} to my calendar with {contact} {date} at {time}", "create_event"),
        ("Put a meeting with {contact} on my calendar for {date} at {time}", "create_event"),
        ("I need to meet with {contact} {date} at {time}", "create_event"),
        ("Can you schedule {topic} with {contact} for {date}", "create_event"),
        ("Block {date} at {time} for {topic} with {contact}", "create_event"),
        ("Arrange a {topic} with {contact} {date}", "create_event"),
        ("Set a meeting with {contact} about {topic} {date} at {time}", "create_event"),
        ("Schedule lunch with {contact} {date}", "create_event"),
        ("Book time with {contact} for {topic} on {date}", "create_event"),
        ("Create an appointment with {contact} {date} at {time}", "create_event"),
        ("Add {topic} with {contact} to calendar for {date}", "create_event"),
    ]

    for _ in range(80):
        template, func = random.choice(create_event_templates)
        contact = random.choice(CONTACTS)
        date = random.choice(DATES)
        time = random.choice(TIMES)
        topic = random.choice(TOPICS)

        user_input = template.format(contact=contact, date=date, time=time, topic=topic)

        params = {"title": f"{topic.title()} with {contact}", "date": date}
        if time in TIMES:
            params["time"] = time
        if "with" in template:
            params["attendee"] = contact.lower()

        output = {"function": "create_event", "parameters": params}
        examples.append({"input": user_input, "output": json.dumps(output)})

    # ============ GET_EVENTS ============
    get_events_templates = [
        ("What's on my calendar {date}", "get_events"),
        ("Show me my schedule for {date}", "get_events"),
        ("What meetings do I have {date}", "get_events"),
        ("Do I have anything scheduled {date}", "get_events"),
        ("What's my agenda for {date}", "get_events"),
        ("List my calendar events for {date}", "get_events"),
        ("What am I doing {date}", "get_events"),
        ("Show my appointments for {date}", "get_events"),
        ("Any meetings {date}", "get_events"),
        ("Check my calendar for {date}", "get_events"),
        ("What's happening {date}", "get_events"),
        ("My schedule {date}", "get_events"),
        ("Do I have any meetings {date}", "get_events"),
        ("What events do I have {date}", "get_events"),
        ("Am I free {date}", "get_events"),
    ]

    for _ in range(50):
        template, func = random.choice(get_events_templates)
        date = random.choice(DATES)

        user_input = template.format(date=date)
        output = {"function": "get_events", "parameters": {"date": date}}
        examples.append({"input": user_input, "output": json.dumps(output)})

    # ============ DELETE_EVENT ============
    delete_event_templates = [
        ("Cancel my {time} meeting {date}", "delete_event"),
        ("Delete the {topic} from my calendar", "delete_event"),
        ("Remove my meeting with {contact} {date}", "delete_event"),
        ("Cancel the meeting with {contact}", "delete_event"),
        ("Delete my {time} appointment {date}", "delete_event"),
        ("Remove the {topic} {date}", "delete_event"),
        ("Cancel {topic} with {contact}", "delete_event"),
        ("I need to cancel my {time} meeting", "delete_event"),
        ("Take off the meeting with {contact} from my calendar", "delete_event"),
        ("Clear my {time} slot {date}", "delete_event"),
    ]

    for _ in range(40):
        template, func = random.choice(delete_event_templates)
        contact = random.choice(CONTACTS)
        date = random.choice(DATES)
        time = random.choice(TIMES)
        topic = random.choice(TOPICS)

        user_input = template.format(contact=contact, date=date, time=time, topic=topic)

        params = {}
        if "{time}" in template:
            params["time"] = time
        if "{date}" in template:
            params["date"] = date
        if "{contact}" in template:
            params["attendee"] = contact.lower()
        if "{topic}" in template:
            params["title"] = topic

        output = {"function": "delete_event", "parameters": params}
        examples.append({"input": user_input, "output": json.dumps(output)})

    # ============ SEND_EMAIL ============
    send_email_templates = [
        ("Send an email to {contact} about {subject}", "send_email"),
        ("Email {contact} regarding {subject}", "send_email"),
        ("Write an email to {contact} about {subject}", "send_email"),
        ("Send {contact} a message about {subject}", "send_email"),
        ("Compose an email to {contact} regarding {subject}", "send_email"),
        ("Email {contact} saying I'll be late", "send_email"),
        ("Send a quick email to {contact} about {subject}", "send_email"),
        ("Message {contact} about the {subject}", "send_email"),
        ("Write to {contact} about {subject}", "send_email"),
        ("Send {contact} an update on {subject}", "send_email"),
        ("Email {contact} to say thank you", "send_email"),
        ("Send a note to {contact} about {subject}", "send_email"),
        ("Draft an email to {contact} regarding {subject}", "send_email"),
        ("Shoot an email to {contact} about {subject}", "send_email"),
        ("Let {contact} know about {subject} via email", "send_email"),
    ]

    for _ in range(60):
        template, func = random.choice(send_email_templates)
        contact = random.choice(CONTACTS)
        subject = random.choice(EMAIL_SUBJECTS)

        user_input = template.format(contact=contact, subject=subject)

        output = {
            "function": "send_email",
            "parameters": {
                "to": contact.lower(),
                "subject": subject.title(),
                "body": f"Regarding {subject}..."
            }
        }
        examples.append({"input": user_input, "output": json.dumps(output)})

    # ============ GET_EMAILS ============
    get_emails_templates = [
        ("Show me my unread emails", "get_emails"),
        ("Check my inbox", "get_emails"),
        ("Any new emails", "get_emails"),
        ("Show my recent emails", "get_emails"),
        ("What emails do I have", "get_emails"),
        ("List my unread messages", "get_emails"),
        ("Check for new emails", "get_emails"),
        ("Show me my inbox", "get_emails"),
        ("Any unread messages", "get_emails"),
        ("What's in my email", "get_emails"),
        ("Show emails from today", "get_emails"),
        ("Check my messages", "get_emails"),
        ("Read my emails", "get_emails"),
        ("Open my inbox", "get_emails"),
        ("Do I have any new emails", "get_emails"),
    ]

    filter_map = {
        "unread": "unread",
        "new": "unread",
        "recent": "recent",
        "today": "today",
        "inbox": "all"
    }

    for _ in range(40):
        template, func = random.choice(get_emails_templates)
        user_input = template

        # Determine filter based on template
        email_filter = "all"
        for key, value in filter_map.items():
            if key in template.lower():
                email_filter = value
                break

        output = {"function": "get_emails", "parameters": {"filter": email_filter}}
        examples.append({"input": user_input, "output": json.dumps(output)})

    # ============ SEARCH_EMAILS ============
    search_emails_templates = [
        ("Find emails from {contact}", "search_emails"),
        ("Search for emails about {subject}", "search_emails"),
        ("Show me emails from {contact} {date_range}", "search_emails"),
        ("Find messages about {subject}", "search_emails"),
        ("Look for emails from {contact}", "search_emails"),
        ("Search inbox for {subject}", "search_emails"),
        ("Find all emails from {contact}", "search_emails"),
        ("Show emails about {subject} from {date_range}", "search_emails"),
        ("Search for messages from {contact}", "search_emails"),
        ("Look up emails about {subject}", "search_emails"),
        ("Find emails mentioning {subject}", "search_emails"),
        ("Search for emails with {contact}", "search_emails"),
        ("Get emails from {contact} {date_range}", "search_emails"),
    ]

    date_ranges = ["last week", "this week", "last month", "yesterday", "this month", "today"]

    for _ in range(50):
        template, func = random.choice(search_emails_templates)
        contact = random.choice(CONTACTS)
        subject = random.choice(EMAIL_SUBJECTS)
        date_range = random.choice(date_ranges)

        user_input = template.format(contact=contact, subject=subject, date_range=date_range)

        params = {}
        if "{contact}" in template:
            params["from"] = contact.lower()
        if "{subject}" in template:
            params["query"] = subject
        if "{date_range}" in template:
            params["date_range"] = date_range

        output = {"function": "search_emails", "parameters": params}
        examples.append({"input": user_input, "output": json.dumps(output)})

    # Shuffle the examples
    random.shuffle(examples)

    return examples

def format_for_training(examples):
    """Format examples in ChatML style for Qwen"""
    formatted = []

    system_prompt = """You are a personal assistant that helps with calendar and email tasks.
When the user asks you to perform an action, respond with a JSON object containing the function name and parameters.
Always respond with valid JSON only, no additional text."""

    for ex in examples:
        formatted.append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ex["input"]},
                {"role": "assistant", "content": ex["output"]}
            ]
        })

    return formatted

if __name__ == "__main__":
    print("Generating training data...")
    examples = generate_training_data()
    formatted = format_for_training(examples)

    # Save to JSONL
    output_file = "training_data.jsonl"
    with open(output_file, 'w') as f:
        for item in formatted:
            f.write(json.dumps(item) + '\n')

    print(f"Generated {len(formatted)} training examples")
    print(f"Saved to {output_file}")

    # Print some examples
    print("\nSample examples:")
    for i, ex in enumerate(formatted[:3]):
        print(f"\n--- Example {i+1} ---")
        print(f"User: {ex['messages'][1]['content']}")
        print(f"Assistant: {ex['messages'][2]['content']}")
