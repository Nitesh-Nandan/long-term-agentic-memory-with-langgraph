"""
Lesson 5: Email Assistant with Semantic + Episodic + Procedural Memory

This lesson extends the email assistant by adding procedural memory capabilities.
The assistant can now learn and update its own instructions based on user feedback.

Key Concepts:
- Procedural memory for dynamic instruction updates
- Multi-prompt optimization
- Self-improving agent behavior
- Long-term memory management
- Adaptive learning from user feedback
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
from langmem import create_manage_memory_tool, create_search_memory_tool, create_multi_prompt_optimizer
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
# PROCEDURAL MEMORY SETUP
# ============================================================================

# Create memory store with embedding index for procedural memory
store = InMemoryStore(
    index={"embed": "openai:text-embedding-3-small"}
)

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
# EMAIL TRIAGE ROUTER WITH PROCEDURAL MEMORY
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
# RESPONSE AGENT WITH PROCEDURAL MEMORY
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

def create_prompt(state, config, store):
    """Create the prompt for the response agent with procedural memory."""
    langgraph_user_id = config['configurable']['langgraph_user_id']
    namespace = (langgraph_user_id, )
    result = store.get(namespace, "agent_instructions")
    if result is None:
        store.put(
            namespace, 
            "agent_instructions", 
            {"prompt": prompt_instructions["agent_instructions"]}
        )
        prompt = prompt_instructions["agent_instructions"]
    else:
        prompt = result.value['prompt']
    
    return [
        {
            "role": "system", 
            "content": agent_system_prompt_memory.format(
                instructions=prompt, 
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
# MAIN EMAIL PROCESSING GRAPH WITH PROCEDURAL MEMORY
# ============================================================================

# Define the state structure for the email processing workflow
class State(TypedDict):
    """State structure for the email processing workflow with procedural memory."""
    email_input: dict  # Contains email details (author, to, subject, email_thread)
    messages: Annotated[list, add_messages]  # Conversation messages


def triage_router(state: State, config, store) -> Command[Literal["response_agent", "__end__"]]:
    """
    Route emails based on their classification with procedural memory.
    
    This function:
    1. Extracts email details from the state
    2. Searches for similar examples in episodic memory
    3. Retrieves procedural memory for triage rules
    4. Uses the LLM router with dynamic rules to classify the email
    5. Routes to the response agent if a reply is needed
    6. Ends the workflow for ignored or notification emails
    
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

    # Get procedural memory for triage rules
    langgraph_user_id = config['configurable']['langgraph_user_id']
    namespace = (langgraph_user_id, )

    # Get ignore rule from procedural memory
    result = store.get(namespace, "triage_ignore")
    if result is None:
        store.put(
            namespace, 
            "triage_ignore", 
            {"prompt": prompt_instructions["triage_rules"]["ignore"]}
        )
        ignore_prompt = prompt_instructions["triage_rules"]["ignore"]
    else:
        ignore_prompt = result.value['prompt']

    # Get notify rule from procedural memory
    result = store.get(namespace, "triage_notify")
    if result is None:
        store.put(
            namespace, 
            "triage_notify", 
            {"prompt": prompt_instructions["triage_rules"]["notify"]}
        )
        notify_prompt = prompt_instructions["triage_rules"]["notify"]
    else:
        notify_prompt = result.value['prompt']

    # Get respond rule from procedural memory
    result = store.get(namespace, "triage_respond")
    if result is None:
        store.put(
            namespace, 
            "triage_respond", 
            {"prompt": prompt_instructions["triage_rules"]["respond"]}
        )
        respond_prompt = prompt_instructions["triage_rules"]["respond"]
    else:
        respond_prompt = result.value['prompt']
    
    # Format the triage prompts with dynamic rules
    system_prompt = triage_system_prompt.format(
        full_name=profile["full_name"],
        name=profile["name"],
        user_profile_background=profile["user_profile_background"],
        triage_no=ignore_prompt,
        triage_notify=notify_prompt,
        triage_email=respond_prompt,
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


# Build the email processing workflow with procedural memory
email_agent = StateGraph(State)
email_agent = email_agent.add_node(triage_router)
email_agent = email_agent.add_node("response_agent", response_agent)
email_agent = email_agent.add_edge(START, "triage_router")
email_agent = email_agent.compile(store=store)


# ============================================================================
# MULTI-PROMPT OPTIMIZER FOR PROCEDURAL MEMORY
# ============================================================================

def create_prompt_optimizer():
    """Create a multi-prompt optimizer for updating procedural memory."""
    optimizer = create_multi_prompt_optimizer(
        "openai:gpt-4o",
        store=store
    )
    return optimizer

def update_procedural_memory_from_feedback(conversations, feedback):
    """Update procedural memory based on user feedback."""
    print("Updating procedural memory from feedback...")
    
    # Define prompts to update
    prompts = [
        {
            "name": "main_agent",
            "prompt": store.get(("lance",), "agent_instructions").value['prompt'],
            "update_instructions": "keep the instructions short and to the point",
            "when_to_update": "Update this prompt whenever there is feedback on how the agent should write emails or schedule events"
        },
        {
            "name": "triage-ignore", 
            "prompt": store.get(("lance",), "triage_ignore").value['prompt'],
            "update_instructions": "keep the instructions short and to the point",
            "when_to_update": "Update this prompt whenever there is feedback on which emails should be ignored"
        },
        {
            "name": "triage-notify",
            "prompt": store.get(("lance",), "triage_notify").value['prompt'],
            "update_instructions": "keep the instructions short and to the point", 
            "when_to_update": "Update this prompt whenever there is feedback on which emails should trigger notifications"
        },
        {
            "name": "triage-respond",
            "prompt": store.get(("lance",), "triage_respond").value['prompt'],
            "update_instructions": "keep the instructions short and to the point",
            "when_to_update": "Update this prompt whenever there is feedback on which emails should be responded to"
        }
    ]
    
    # Create optimizer and update prompts
    optimizer = create_prompt_optimizer()
    result = optimizer.optimize(
        conversations=conversations,
        feedback=feedback,
        prompts=prompts
    )
    
    print("Procedural memory updated successfully")
    return result


# ============================================================================
# DEMONSTRATION AND TESTING
# ============================================================================

def test_current_behavior():
    """Test the current behavior of the email agent."""
    print("Testing current email agent behavior...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    email_input = {
        "author": "Alice Jones <alice.jones@bar.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Quick question about API documentation",
        "email_thread": """Hi John,

Urgent issue - your service is down. Is there a reason why""",
    }
    
    response = email_agent.invoke(
        {"email_input": email_input},
        config=config
    )
    
    print("Current behavior response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

def examine_procedural_memory():
    """Examine the current procedural memory contents."""
    print("\nExamining procedural memory...")
    
    print("Agent instructions:")
    print(store.get(("lance",), "agent_instructions").value['prompt'])
    
    print("\nTriage respond rule:")
    print(store.get(("lance",), "triage_respond").value['prompt'])
    
    print("\nTriage ignore rule:")
    print(store.get(("lance",), "triage_ignore").value['prompt'])
    
    print("\nTriage notify rule:")
    print(store.get(("lance",), "triage_notify").value['prompt'])

def test_procedural_memory_update():
    """Test updating procedural memory from feedback."""
    print("\nTesting procedural memory update...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    # Get a conversation for feedback
    email_input = {
        "author": "Alice Jones <alice.jones@bar.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Quick question about API documentation",
        "email_thread": """Hi John,

Urgent issue - your service is down. Is there a reason why""",
    }
    
    response = email_agent.invoke(
        {"email_input": email_input},
        config=config
    )
    
    # Create feedback for the conversation
    conversations = [
        (
            response['messages'],
            "Always sign your emails `John Doe`"
        )
    ]
    
    # Update procedural memory
    result = update_procedural_memory_from_feedback(conversations, "Improve email signing")
    
    print("Memory update result:", result)
    return result

def test_improved_behavior():
    """Test the improved behavior after procedural memory update."""
    print("\nTesting improved behavior...")
    config = {"configurable": {"langgraph_user_id": "lance"}}
    
    email_input = {
        "author": "Bob Smith <bob.smith@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Meeting Request",
        "email_thread": """Hi John,

Can we schedule a meeting to discuss the new project requirements?

Thanks,
Bob""",
    }
    
    response = email_agent.invoke(
        {"email_input": email_input},
        config=config
    )
    
    print("Improved behavior response:")
    for m in response["messages"]:
        print(f"{m.role}: {m.content}")
    
    return response

if __name__ == "__main__":
    print("Lesson 5: Email Assistant with Semantic + Episodic + Procedural Memory")
    print("=" * 70)
    
    # Test current behavior
    test_current_behavior()
    
    # Examine procedural memory
    examine_procedural_memory()
    
    # Test procedural memory update
    test_procedural_memory_update()
    
    # Test improved behavior
    test_improved_behavior() 