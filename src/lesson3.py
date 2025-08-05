"""
Lesson 3: Email Assistant with Semantic Memory

This lesson extends the email assistant from Lesson 2 by adding memory capabilities.
The assistant can now remember details from previous emails and conversations.

Key Concepts:
- Semantic memory storage and retrieval
- Memory tools for persistent information
- Enhanced email processing with context awareness
- Long-term conversation memory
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
from langmem import create_manage_memory_tool, create_search_memory_tool
from prompts import triage_system_prompt, triage_user_prompt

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
# EMAIL TRIAGE ROUTER
# ============================================================================

# Initialize the language model
llm = init_chat_model(model="openai:gpt-4o-mini")

class Router(BaseModel):
    """
    Structured output model for email classification.
    
    The router analyzes incoming emails and categorizes them into three types:
    - ignore: Emails that can be safely ignored
    - notify: Important information that doesn't require a response
    - respond: Emails that need a direct response
    """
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
    """Send an email to the specified recipient."""
    return f"Email sent to {to} with subject '{subject}': {content}"

@tool
def schedule_meeting(
    attendees: list[str], 
    subject: str, 
    duration_minutes: int, 
    preferred_day: str
) -> str:
    """Schedule a meeting with the specified attendees."""
    return f"Meeting scheduled: {subject} with {attendees} on {preferred_day} for {duration_minutes} minutes"

@tool
def check_calendar_availability(day: str) -> str:
    """Check available time slots for a given day."""
    return f"You have available time slots on {day} at 9:00 AM, 2:00 PM, and 4:00 PM."


# ============================================================================
# MEMORY SETUP
# ============================================================================

# Create memory tools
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

# Create memory store
from langgraph.store.memory import InMemoryStore
store = InMemoryStore(
    index={"embed": "openai:text-embedding-3-small"}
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
    "anthropic:claude-3-5-sonnet-latest",
    tools=tools,
    prompt=create_prompt,
    # Use this to ensure the store is passed to the agent 
    store=store
)


# ============================================================================
# MAIN EMAIL PROCESSING GRAPH WITH MEMORY
# ============================================================================

# Define the state structure for the email processing workflow
class State(TypedDict):
    """State structure for the email processing workflow with memory."""
    email_input: dict  # Contains email details (author, to, subject, email_thread)
    messages: Annotated[list, add_messages]  # Conversation messages


def triage_router(state: State) -> Command[Literal["response_agent", "__end__"]]:
    """
    Route emails based on their classification.
    
    This function:
    1. Extracts email details from the state
    2. Uses the LLM router to classify the email
    3. Routes to the response agent if a reply is needed
    4. Ends the workflow for ignored or notification emails
    
    Returns:
        Command: Either routes to response_agent or ends the workflow
    """
    # Extract email details
    author = state['email_input']['author']
    to = state['email_input']['to']
    subject = state['email_input']['subject']
    email_thread = state['email_input']['email_thread']

    # Format the triage prompts
    system_prompt = triage_system_prompt.format(
        full_name=profile["full_name"],
        name=profile["name"],
        user_profile_background=profile["user_profile_background"],
        triage_no=prompt_instructions["triage_rules"]["ignore"],
        triage_notify=prompt_instructions["triage_rules"]["notify"],
        triage_email=prompt_instructions["triage_rules"]["respond"],
        examples=None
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


# Build the email processing workflow with memory
email_agent = StateGraph(State)
email_agent = email_agent.add_node("triage_router", triage_router)
email_agent = email_agent.add_node("response_agent", response_agent)
email_agent = email_agent.add_edge(START, "triage_router")
email_agent = email_agent.compile(store=store)


# ============================================================================
# DEMONSTRATION AND TESTING
# ============================================================================

def test_memory_storage():
    """Test the memory storage functionality."""
    print("Testing memory storage...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    response = response_agent.invoke(
        {"messages": [{"role": "user", "content": "Jim is my friend"}]},
        config=config
    )
    
    print("Memory storage response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

def test_memory_retrieval():
    """Test the memory retrieval functionality."""
    print("\nTesting memory retrieval...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    response = response_agent.invoke(
        {"messages": [{"role": "user", "content": "who is jim?"}]},
        config=config
    )
    
    print("Memory retrieval response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

def test_email_with_memory():
    """Test email processing with memory capabilities."""
    print("\nTesting email processing with memory...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    email_input = {
        "author": "Alice Smith <alice.smith@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Quick question about API documentation",
        "email_thread": """Hi John,

I was reviewing the API documentation for the new authentication service and noticed a few endpoints seem to be missing from the specs. Could you help clarify if this was intentional or if we should update the docs?

Specifically, I'm looking at:
- /auth/refresh
- /auth/validate

Thanks!
Alice""",
    }
    
    response = email_agent.invoke(
        {"email_input": email_input},
        config=config
    )
    
    print("Email processing response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

def test_follow_up_email():
    """Test follow-up email processing with memory."""
    print("\nTesting follow-up email with memory...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    email_input = {
        "author": "Alice Smith <alice.smith@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Follow up",
        "email_thread": """Hi John,

Any update on my previous ask?""",
    }
    
    response = email_agent.invoke(
        {"email_input": email_input}, 
        config=config
    )
    
    print("Follow-up email response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

def explore_memory_store():
    """Explore the memory store contents."""
    print("\nExploring memory store...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    # List namespaces
    print("Available namespaces:")
    print(store.list_namespaces())
    
    # Search all memories
    print("\nAll memories:")
    print(store.search(('email_assistant', 'lance', 'collection')))
    
    # Search for specific content
    print("\nSearching for 'jim':")
    print(store.search(('email_assistant', 'lance', 'collection'), query="jim"))

if __name__ == "__main__":
    print("Lesson 3: Email Assistant with Semantic Memory")
    print("=" * 50)
    
    # Test memory functionality
    test_memory_storage()
    test_memory_retrieval()
    
    # Test email processing with memory
    test_email_with_memory()
    test_follow_up_email()
    
    # Explore memory store
    explore_memory_store() 