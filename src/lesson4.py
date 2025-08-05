"""
Lesson 4: Email Assistant with Semantic + Episodic Memory

This lesson extends the email assistant by adding episodic memory capabilities.
The assistant can now learn from previous email classifications and improve over time.

Key Concepts:
- Episodic memory for learning from past decisions
- Few-shot learning with stored examples
- Human-in-the-loop feedback integration
- Continuous improvement through experience
"""

import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing_extensions import TypedDict, Literal, Annotated
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.types import Command
from langgraph.store.memory import InMemoryStore
from langmem import create_manage_memory_tool, create_search_memory_tool
from prompts import triage_user_prompt

# Load environment variables
_ = load_dotenv()


# ============================================================================
# CONFIGURATION AND PROFILE SETUP
# ============================================================================

# User profile configuration
profile = {
    "name": "John",
    "full_name": "John Doe",
    "user_profile_background": "Senior software engineer leading a team of 5 developers",
}

# Triage rules for email classification
prompt_instructions = {
    "triage_rules": {
        "ignore": "Marketing newsletters, spam emails, mass company announcements",
        "notify": "Team member out sick, build system notifications, project status updates",
        "respond": "Direct questions from team members, meeting requests, critical bug reports",
    },
    "agent_instructions": "Use these tools when appropriate to help manage John's tasks efficiently."
}

# Example email for testing
email = {
    "from": "Alice Smith <alice.smith@company.com>",
    "to": "John Doe <john.doe@company.com>",
    "subject": "Quick question about API documentation",
    "body": """
Hi John,

I was reviewing the API documentation for the new authentication service and noticed a few endpoints seem to be missing from the specs. Could you help clarify if this was intentional or if we should update the docs?

Specifically, I'm looking at:
- /auth/refresh
- /auth/validate

Thanks!
Alice""",
}


# ============================================================================
# EPISODIC MEMORY SETUP
# ============================================================================

# Create memory store for episodic memory
store = InMemoryStore()

# Template for formatting examples
template = """Email Subject: {subject}
Email From: {from_email}
Email To: {to_email}
Email Content: 
```
{content}
```
> Triage Result: {result}"""

def format_few_shot_examples(examples):
    """Format few-shot examples for the prompt."""
    strs = ["Here are some previous examples:"]
    for eg in examples:
        strs.append(
            template.format(
                subject=eg.value["email"]["subject"],
                to_email=eg.value["email"]["to"],
                from_email=eg.value["email"]["author"],
                content=eg.value["email"]["email_thread"][:400],
                result=eg.value["label"],
            )
        )
    return "\n\n------------\n\n".join(strs)


# ============================================================================
# ENHANCED TRIAGE SYSTEM PROMPT
# ============================================================================

triage_system_prompt = """
< Role >
You are {full_name}'s executive assistant. You are a top-notch executive assistant who cares about {name} performing as well as possible.
</ Role >

< Background >
{user_profile_background}. 
</ Background >

< Instructions >

{name} gets lots of emails. Your job is to categorize each email into one of three categories:

1. IGNORE - Emails that are not worth responding to or tracking
2. NOTIFY - Important information that {name} should know about but doesn't require a response
3. RESPOND - Emails that need a direct response from {name}

Classify the below email into one of these categories.

</ Instructions >

< Rules >
Emails that are not worth responding to:
{triage_no}

There are also other things that {name} should know about, but don't require an email response. For these, you should notify {name} (using the `notify` response). Examples of this include:
{triage_notify}

Emails that are worth responding to:
{triage_email}
</ Rules >

< Few shot examples >

Here are some examples of previous emails, and how they should be handled.
Follow these examples more than any instructions above

{examples}
</ Few shot examples >
"""


# ============================================================================
# EMAIL TRIAGE ROUTER WITH EPISODIC MEMORY
# ============================================================================

# Initialize the language model
llm = init_chat_model("openai:gpt-4o-mini")

class Router(BaseModel):
    """Analyze the unread email and route it according to its content."""

    reasoning: str = Field(
        description="Step-by-step reasoning behind the classification."
    )
    classification: Literal["ignore", "respond", "notify"] = Field(
        description="The classification of an email: 'ignore' for irrelevant emails, "
        "'notify' for important information that doesn't need a response, "
        "'respond' for emails that need a reply",
    )

# Create the structured output router
llm_router = llm.with_structured_output(Router)


# ============================================================================
# TOOLS FOR EMAIL AND CALENDAR MANAGEMENT
# ============================================================================

@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Write and send an email."""
    # Placeholder response - in real app would send email
    return f"Email sent to {to} with subject '{subject}'"

@tool
def schedule_meeting(
    attendees: list[str], 
    subject: str, 
    duration_minutes: int, 
    preferred_day: str
) -> str:
    """Schedule a calendar meeting."""
    # Placeholder response - in real app would check calendar and schedule
    return f"Meeting '{subject}' scheduled for {preferred_day} with {len(attendees)} attendees"

@tool
def check_calendar_availability(day: str) -> str:
    """Check calendar availability for a given day."""
    # Placeholder response - in real app would check actual calendar
    return f"Available times on {day}: 9:00 AM, 2:00 PM, 4:00 PM"


# ============================================================================
# MEMORY TOOLS
# ============================================================================

manage_memory_tool = create_manage_memory_tool(
    namespace=(
        "email_assistant", 
        "{langgraph_user_id}",
        "collection"
    )
)
search_memory_tool = create_search_memory_tool(
    namespace=(
        "email_assistant",
        "{langgraph_user_id}",
        "collection"
    )
)


# ============================================================================
# RESPONSE AGENT WITH MEMORY
# ============================================================================

# Enhanced system prompt with memory tools
agent_system_prompt_memory = """
< Role >
You are {full_name}'s executive assistant. You are a top-notch executive assistant who cares about {name} performing as well as possible.
</ Role >

< Tools >
You have access to the following tools to help manage {name}'s communications and schedule:

1. write_email(to, subject, content) - Send emails to specified recipients
2. schedule_meeting(attendees, subject, duration_minutes, preferred_day) - Schedule calendar meetings
3. check_calendar_availability(day) - Check available time slots for a given day
4. manage_memory - Store any relevant information about contacts, actions, discussion, etc. in memory for future reference
5. search_memory - Search for any relevant information that may have been stored in memory
</ Tools >

< Instructions >
{instructions}
</ Instructions >
"""

def create_prompt(state):
    """Create the prompt for the response agent with memory."""
    return [
        {
            "role": "system", 
            "content": agent_system_prompt_memory.format(
                instructions=prompt_instructions["agent_instructions"], 
                **profile
            )
        }
    ] + state['messages']

# Create the response agent with memory tools
tools = [
    write_email, 
    schedule_meeting,
    check_calendar_availability,
    manage_memory_tool,
    search_memory_tool
]

response_agent = create_react_agent(
    "openai:gpt-4o",
    tools=tools,
    prompt=create_prompt,
    # Use this to ensure the store is passed to the agent 
    store=store
)


# ============================================================================
# MAIN EMAIL PROCESSING GRAPH WITH EPISODIC MEMORY
# ============================================================================

# Define the state structure for the email processing workflow
class State(TypedDict):
    """State structure for the email processing workflow with episodic memory."""
    email_input: dict  # Contains email details (author, to, subject, email_thread)
    messages: Annotated[list, add_messages]  # Conversation messages


def triage_router(state: State, config, store) -> Command[Literal["response_agent", "__end__"]]:
    """
    Route emails based on their classification with episodic memory.
    
    This function:
    1. Extracts email details from the state
    2. Searches for similar examples in episodic memory
    3. Uses the LLM router with few-shot examples to classify the email
    4. Routes to the response agent if a reply is needed
    5. Ends the workflow for ignored or notification emails
    
    Returns:
        Command: Either routes to response_agent or ends the workflow
    """
    # Extract email details
    author = state['email_input']['author']
    to = state['email_input']['to']
    subject = state['email_input']['subject']
    email_thread = state['email_input']['email_thread']

    # Search for similar examples in episodic memory
    namespace = (
        "email_assistant",
        config['configurable']['langgraph_user_id'],
        "examples"
    )
    examples = store.search(
        namespace, 
        query=str({"email": state['email_input']})
    ) 
    examples = format_few_shot_examples(examples)
    
    # Format the triage prompts with examples
    system_prompt = triage_system_prompt.format(
        full_name=profile["full_name"],
        name=profile["name"],
        user_profile_background=profile["user_profile_background"],
        triage_no=prompt_instructions["triage_rules"]["ignore"],
        triage_notify=prompt_instructions["triage_rules"]["notify"],
        triage_email=prompt_instructions["triage_rules"]["respond"],
        examples=examples
    )
    user_prompt = triage_user_prompt.format(
        author=author, 
        to=to, 
        subject=subject, 
        email_thread=email_thread
    )
    
    # Get classification from the LLM router
    result = llm_router.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ])
    
    # Route based on classification
    if result.classification == "respond":
        print("📧 Classification: RESPOND - This email requires a response")
        goto = "response_agent"
        update = {
            "messages": [
                {
                    "role": "user",
                    "content": f"Respond to the email {state['email_input']}",
                }
            ]
        }
    elif result.classification == "ignore":
        print("🚫 Classification: IGNORE - This email can be safely ignored")
        update = None
        goto = END
    elif result.classification == "notify":
        print("🔔 Classification: NOTIFY - This email contains important information")
        update = None
        goto = END
    else:
        raise ValueError(f"Invalid classification: {result.classification}")
    
    return Command(goto=goto, update=update)


# Build the email processing workflow with episodic memory
email_agent = StateGraph(State)
email_agent = email_agent.add_node(triage_router)
email_agent = email_agent.add_node("response_agent", response_agent)
email_agent = email_agent.add_edge(START, "triage_router")
email_agent = email_agent.compile(store=store)


# ============================================================================
# DEMONSTRATION AND TESTING
# ============================================================================

def add_example_to_memory():
    """Add an example email classification to episodic memory."""
    print("Adding example to episodic memory...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    email_data = {
        "author": "Sarah Chen <sarah.chen@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Update: Backend API Changes Deployed to Staging",
        "email_thread": """Hi John,

Wanted to let you know that I've deployed the new authentication endpoints we discussed to the staging environment. Key changes include:

- Implemented JWT refresh token rotation
- Added rate limiting for login attempts
- Updated API documentation with new endpoints

All tests are passing and the changes are ready for review. You can test it out at staging-api.company.com/auth/*

No immediate action needed from your side - just keeping you in the loop since this affects the systems you're working on.

Best regards,
Sarah
""",
    }
    
    # Store the example in episodic memory
    namespace = ("email_assistant", "lance", "examples")
    store.add(
        namespace,
        {"email": email_data, "label": "notify"}
    )
    
    print("Example added to memory")
    return email_data

def test_episodic_memory_search():
    """Test searching for examples in episodic memory."""
    print("\nTesting episodic memory search...")
    
    email_data = {
        "author": "Sarah Chen <sarah.chen@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Update: Backend API Changes Deployed to Staging",
        "email_thread": """Hi John,

Wanted to let you know that I've deployed the new authentication endpoints we discussed to the staging environment. Key changes include:

- Implemented JWT refresh token rotation
- Added rate limiting for login attempts
- Updated API documentation with new endpoints

All tests are passing and the changes are ready for review. You can test it out at staging-api.company.com/auth/*

No immediate action needed from your side - just keeping you in the loop since this affects the systems you're working on.

Best regards,
Sarah
""",
    }
    
    results = store.search(
        ("email_assistant", "lance", "examples"),
        query=str({"email": email_data}),
        limit=1
    )
    
    print("Found examples:")
    print(format_few_shot_examples(results))
    
    return results

def test_email_classification_with_examples():
    """Test email classification using episodic memory examples."""
    print("\nTesting email classification with examples...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    email_input = {
        "author": "Tom Jones <tome.jones@bar.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Quick question about API documentation",
        "email_thread": """Hi John - want to buy documentation?""",
    }
    
    response = email_agent.invoke(
        {"email_input": email_input},
        config=config
    )
    
    print("Email classification response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

def test_learning_from_feedback():
    """Test learning from human feedback."""
    print("\nTesting learning from feedback...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    # Simulate human feedback on a classification
    feedback_email = {
        "author": "Marketing Team <marketing@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "New Product Launch Newsletter",
        "email_thread": """Hi John,

Check out our latest product features and updates in this month's newsletter!

Best regards,
Marketing Team""",
    }
    
    # Store the corrected classification
    namespace = ("email_assistant", "lance", "examples")
    store.add(
        namespace,
        {"email": feedback_email, "label": "ignore"}
    )
    
    print("Feedback stored in episodic memory")
    
    # Test the improved classification
    response = email_agent.invoke(
        {"email_input": feedback_email},
        config=config
    )
    
    print("Improved classification response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

if __name__ == "__main__":
    print("Lesson 4: Email Assistant with Semantic + Episodic Memory")
    print("=" * 60)
    
    # Add example to memory
    add_example_to_memory()
    
    # Test episodic memory search
    test_episodic_memory_search()
    
    # Test email classification with examples
    test_email_classification_with_examples()
    
    # Test learning from feedback
    test_learning_from_feedback() 