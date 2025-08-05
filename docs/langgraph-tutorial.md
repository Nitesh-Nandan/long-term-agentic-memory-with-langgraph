# LangGraph Tutorial: Building Intelligent Agent Workflows

This tutorial demonstrates how to build intelligent agent workflows using LangGraph, based on patterns from the email assistant codebase.

## Table of Contents

1. [Introduction to LangGraph](#introduction)
2. [Core Concepts](#core-concepts)
3. [State Management](#state-management)
4. [Building Graphs](#building-graphs)
5. [Routing and Control Flow](#routing-and-control-flow)
6. [Prebuilt Agents](#prebuilt-agents)
7. [Memory Integration](#memory-integration)
8. [Advanced Patterns](#advanced-patterns)
9. [Best Practices](#best-practices)

---

## Introduction

LangGraph is a framework for building stateful, multi-actor applications with LLMs. It's particularly powerful for creating complex workflows where different agents or nodes need to collaborate and share state.

### Key Benefits
- **Stateful Workflows**: Maintain context across multiple steps
- **Conditional Routing**: Make decisions and route to different nodes
- **Tool Integration**: Seamlessly integrate with LangChain tools
- **Memory Management**: Built-in support for persistent memory
- **Type Safety**: Full TypeScript/Python type support

---

## Core Concepts

### 1. StateGraph
The main building block for creating workflows. It manages the flow between different nodes and maintains state.

```python
from langgraph.graph import StateGraph, START, END

# Create a new graph
workflow = StateGraph(State)
```

### 2. Nodes
Functions that perform specific tasks. They receive state as input and can modify it.

```python
def my_node(state: State) -> State:
    # Process the state
    return state
```

### 3. Edges
Connections between nodes that define the flow of execution.

```python
# Add edges to define flow
workflow.add_edge(START, "first_node")
workflow.add_edge("first_node", "second_node")
workflow.add_edge("second_node", END)
```

### 4. Commands
Special return values that control routing and state updates.

```python
from langgraph.types import Command

def router_node(state: State) -> Command:
    if condition:
        return Command(goto="node_a", update={"key": "value"})
    else:
        return Command(goto="node_b")
```

---

## State Management

### Defining State Structure

State in LangGraph is defined using TypedDict, providing type safety and clear structure.

```python
from typing_extensions import TypedDict, Annotated
from langgraph.graph import add_messages

class State(TypedDict):
    """State structure for the workflow."""
    email_input: dict  # Contains email details
    messages: Annotated[list, add_messages]  # Conversation messages
    user_id: str  # User identifier
    metadata: dict  # Additional context
```

### State Annotations

Use `Annotated` with special functions to define how state should be handled:

```python
# Messages are automatically merged
messages: Annotated[list, add_messages]

# Other fields are replaced
user_id: str
metadata: dict
```

### Accessing and Modifying State

```python
def process_node(state: State) -> State:
    # Access state
    email = state['email_input']
    messages = state['messages']
    
    # Modify state
    new_state = {
        **state,
        'metadata': {'processed': True},
        'messages': messages + [new_message]
    }
    
    return new_state
```

---

## Building Graphs

### Step 1: Define State and Nodes

```python
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
from typing import Literal

# Define state
class State(TypedDict):
    email_input: dict
    messages: Annotated[list, add_messages]

# Define nodes
def triage_node(state: State) -> Command[Literal["respond", "ignore", "notify"]]:
    # Analyze email and decide action
    if needs_response(state['email_input']):
        return Command(goto="respond")
    elif should_ignore(state['email_input']):
        return Command(goto="ignore")
    else:
        return Command(goto="notify")

def respond_node(state: State) -> State:
    # Generate response
    response = generate_response(state['email_input'])
    return {
        **state,
        'messages': state['messages'] + [{'role': 'assistant', 'content': response}]
    }

def ignore_node(state: State) -> State:
    # Log ignored email
    return state

def notify_node(state: State) -> State:
    # Send notification
    return state
```

### Step 2: Build the Graph

```python
# Create graph
workflow = StateGraph(State)

# Add nodes
workflow.add_node("triage", triage_node)
workflow.add_node("respond", respond_node)
workflow.add_node("ignore", ignore_node)
workflow.add_node("notify", notify_node)

# Add edges
workflow.add_edge(START, "triage")
workflow.add_edge("triage", "respond")
workflow.add_edge("triage", "ignore")
workflow.add_edge("triage", "notify")
workflow.add_edge("respond", END)
workflow.add_edge("ignore", END)
workflow.add_edge("notify", END)

# Compile the graph
app = workflow.compile()
```

### Step 3: Execute the Workflow

```python
# Run the workflow
result = app.invoke({
    "email_input": {
        "from": "alice@company.com",
        "subject": "API Documentation Question",
        "body": "Can you help with the API docs?"
    },
    "messages": []
})
```

---

## Routing and Control Flow

### Conditional Routing

Use `Command` objects to implement conditional routing based on logic:

```python
def email_router(state: State) -> Command[Literal["response_agent", "__end__"]]:
    # Analyze email content
    classification = classify_email(state['email_input'])
    
    if classification == "respond":
        return Command(
            goto="response_agent",
            update={
                "messages": [{
                    "role": "user",
                    "content": f"Respond to: {state['email_input']}"
                }]
            }
        )
    elif classification == "ignore":
        return Command(goto=END)  # End workflow
    else:
        return Command(goto=END)
```

### State Updates During Routing

You can update state when routing to the next node:

```python
def router_with_update(state: State) -> Command:
    return Command(
        goto="next_node",
        update={
            "messages": state['messages'] + [new_message],
            "metadata": {"routed": True}
        }
    )
```

### Complex Routing Patterns

```python
def advanced_router(state: State) -> Command:
    # Multiple conditions
    if is_urgent(state):
        return Command(goto="urgent_handler")
    elif is_spam(state):
        return Command(goto="spam_filter")
    elif needs_approval(state):
        return Command(goto="approval_workflow")
    else:
        return Command(goto="standard_handler")
```

---

## Prebuilt Agents

### React Agent

LangGraph provides prebuilt agents that can be used as nodes in your workflow:

```python
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool

# Define tools
@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Send an email to the specified recipient."""
    return f"Email sent to {to} with subject '{subject}'"

@tool
def schedule_meeting(attendees: list[str], subject: str, duration: int) -> str:
    """Schedule a meeting with the specified attendees."""
    return f"Meeting scheduled: {subject} with {attendees}"

# Create agent
tools = [write_email, schedule_meeting]

def create_prompt(state):
    return [
        {
            "role": "system",
            "content": "You are a helpful assistant. Use tools when needed."
        }
    ] + state['messages']

agent = create_react_agent(
    "openai:gpt-4o",
    tools=tools,
    prompt=create_prompt
)
```

### Using Agents in Graphs

```python
# Add agent as a node
workflow.add_node("response_agent", agent)

# The agent will automatically handle tool calls and responses
```

---

## Memory Integration

### Memory Store Setup

```python
from langgraph.store.memory import InMemoryStore

# Create memory store
store = InMemoryStore(
    index={"embed": "openai:text-embedding-3-small"}
)

# Compile graph with memory
app = workflow.compile(store=store)
```

### Memory Tools

```python
from langmem import create_manage_memory_tool, create_search_memory_tool

# Create memory tools
manage_memory_tool = create_manage_memory_tool(
    namespace=("app_name", "{user_id}", "collection")
)
search_memory_tool = create_search_memory_tool(
    namespace=("app_name", "{user_id}", "collection")
)

# Add to agent tools
tools = [manage_memory_tool, search_memory_tool]
```

### Configuration

```python
# Pass configuration to include user context
config = {"configurable": {"langgraph_user_id": "user123"}}

result = app.invoke(
    {"messages": [{"role": "user", "content": "Hello"}]},
    config=config
)
```

---

## Advanced Patterns

### Multi-Parameter Nodes

Nodes can receive additional parameters beyond state:

```python
def node_with_params(state: State, config: dict, store) -> State:
    user_id = config['configurable']['langgraph_user_id']
    # Use store for memory operations
    return state

# Add to graph
workflow.add_node("node_with_params", node_with_params)
```

### Dynamic Prompt Creation

```python
def create_dynamic_prompt(state: State, config: dict, store) -> list:
    user_id = config['configurable']['langgraph_user_id']
    
    # Retrieve user-specific instructions from memory
    instructions = store.get((user_id,), "instructions")
    
    return [
        {
            "role": "system",
            "content": f"You are an assistant for user {user_id}. {instructions}"
        }
    ] + state['messages']
```

### Error Handling

```python
def safe_node(state: State) -> State:
    try:
        # Process state
        result = process_data(state)
        return {**state, "result": result}
    except Exception as e:
        # Handle error gracefully
        return {
            **state,
            "error": str(e),
            "status": "failed"
        }
```

---

## Best Practices

### 1. State Design
- **Keep state minimal**: Only include necessary data
- **Use clear names**: Make state keys self-documenting
- **Type everything**: Use TypedDict for type safety

### 2. Node Design
- **Single responsibility**: Each node should do one thing well
- **Pure functions**: Avoid side effects when possible
- **Error handling**: Always handle potential failures

### 3. Routing Logic
- **Clear conditions**: Make routing logic explicit and readable
- **Default cases**: Always handle unexpected conditions
- **State updates**: Be careful with state modifications during routing

### 4. Memory Management
- **Namespace organization**: Use hierarchical namespaces
- **User isolation**: Ensure proper user context
- **Performance**: Monitor memory size and retrieval performance

### 5. Testing
- **Unit tests**: Test individual nodes in isolation
- **Integration tests**: Test complete workflows
- **Edge cases**: Test error conditions and boundary cases

### Example Testing Pattern

```python
def test_triage_node():
    # Test data
    state = {
        "email_input": {
            "from": "test@example.com",
            "subject": "Test",
            "body": "Test content"
        },
        "messages": []
    }
    
    # Test node
    result = triage_node(state)
    
    # Assertions
    assert isinstance(result, Command)
    assert result.goto in ["respond", "ignore", "notify"]
```

---

## Common Patterns

### Email Processing Workflow

```python
# Complete email processing example
class EmailState(TypedDict):
    email_input: dict
    messages: Annotated[list, add_messages]
    classification: str
    response: str

def email_workflow():
    workflow = StateGraph(EmailState)
    
    # Add nodes
    workflow.add_node("classify", classify_email)
    workflow.add_node("respond", generate_response)
    workflow.add_node("log", log_result)
    
    # Add edges
    workflow.add_edge(START, "classify")
    workflow.add_edge("classify", "respond")
    workflow.add_edge("respond", "log")
    workflow.add_edge("log", END)
    
    return workflow.compile()
```

### Multi-Agent Collaboration

```python
def multi_agent_workflow():
    workflow = StateGraph(State)
    
    # Different specialized agents
    workflow.add_node("analyzer", analysis_agent)
    workflow.add_node("writer", writing_agent)
    workflow.add_node("reviewer", review_agent)
    
    # Sequential workflow
    workflow.add_edge(START, "analyzer")
    workflow.add_edge("analyzer", "writer")
    workflow.add_edge("writer", "reviewer")
    workflow.add_edge("reviewer", END)
    
    return workflow.compile()
```

---

## Conclusion

LangGraph provides a powerful framework for building complex, stateful AI workflows. By understanding these core concepts and patterns, you can create sophisticated applications that maintain context, make intelligent routing decisions, and integrate seamlessly with external tools and memory systems.

The key is to start simple and gradually add complexity as needed. Focus on clear state design, well-defined nodes, and explicit routing logic to build maintainable and scalable applications. 