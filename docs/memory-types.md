# Memory Types in Agentic AI Systems

This document explains the different types of memory implemented in the email assistant codebase, their use cases, and implementation details.

## Overview

The codebase demonstrates three main types of memory, each inspired by cognitive science and tailored for different agentic use cases:

1. **Semantic Memory** - General knowledge and facts
2. **Episodic Memory** - Past experiences and examples  
3. **Procedural Memory** - Instructions and behavioral patterns

---

## 1. Semantic Memory

### What it is
Semantic memory stores general knowledge, facts, and persistent information that the agent should remember across conversations. It's used for storing and retrieving facts, user preferences, and context that are not tied to a specific event.

### Use Cases
- **User Preferences**: Remembering that "Jim is my friend" or "I prefer short emails"
- **Contact Information**: Storing details about people, their roles, and relationships
- **Context Awareness**: Maintaining knowledge about ongoing projects or discussions
- **Persistent Facts**: Information that should be available across all conversations

### Implementation
```python
# Memory tools with namespace for organization
manage_memory_tool = create_manage_memory_tool(
    namespace=("email_assistant", "{langgraph_user_id}", "collection")
)
search_memory_tool = create_search_memory_tool(
    namespace=("email_assistant", "{langgraph_user_id}", "collection")
)

# Vector store for semantic search
store = InMemoryStore(
    index={"embed": "openai:text-embedding-3-small"}
)
```

### Key Features
- **Semantic Search**: Uses embeddings to find relevant memories
- **Persistent Storage**: Information survives across sessions
- **Namespace Organization**: Structured storage by user and context
- **CRUD Operations**: Create, read, update, delete memories

---

## 2. Episodic Memory

### What it is
Episodic memory stores specific experiences, examples, and past decisions. It enables the agent to learn from previous interactions and improve its decision-making over time.

### Use Cases
- **Few-shot Learning**: Using past email classifications as examples
- **Decision History**: Remembering how similar situations were handled
- **Feedback Integration**: Learning from user corrections and preferences
- **Pattern Recognition**: Identifying recurring scenarios and their outcomes

### Implementation
```python
# Store examples with structured format
template = """Email Subject: {subject}
Email From: {from_email}
Email To: {to_email}
Email Content: 
```
{content}
```
> Triage Result: {result}"""

# Store in episodic memory
namespace = ("email_assistant", "lance", "examples")
store.add(
    namespace,
    {"email": email_data, "label": "notify"}
)
```

### Key Features
- **Example-based Learning**: Stores concrete examples for future reference
- **Structured Format**: Consistent template for easy retrieval
- **Feedback Loop**: Integrates user corrections to improve future decisions
- **Contextual Search**: Finds relevant examples based on current situation

---

## 3. Procedural Memory

### What it is
Procedural memory stores and updates the agent's own instructions and behavioral patterns. It enables the agent to learn and adapt its behavior based on feedback.

### Use Cases
- **Dynamic Instructions**: Updating how the agent should respond to emails
- **Behavioral Adaptation**: Learning preferred communication styles
- **Self-Improvement**: Optimizing prompts based on user feedback
- **Multi-Prompt Management**: Coordinating different instruction sets

### Implementation
```python
# Multi-prompt optimizer for procedural memory
from langmem import create_multi_prompt_optimizer

optimizer = create_multi_prompt_optimizer(
    "openai:gpt-4o",
    store=store
)

# Update prompts based on feedback
prompts = [
    {
        "name": "main_agent",
        "prompt": store.get(("lance",), "agent_instructions").value['prompt'],
        "update_instructions": "keep the instructions short and to the point",
        "when_to_update": "Update this prompt whenever there is feedback on how the agent should write emails or schedule events"
    },
    # ... more prompts
]

result = optimizer.optimize(
    conversations=conversations,
    feedback=feedback,
    prompts=prompts
)
```

### Key Features
- **Self-Modifying**: Agent can update its own instructions
- **Feedback-Driven**: Learns from user corrections and preferences
- **Multi-Prompt Coordination**: Manages different instruction sets
- **Continuous Improvement**: Adapts behavior over time

---

## Memory Integration

### How They Work Together
1. **Semantic Memory** provides persistent context and facts
2. **Episodic Memory** offers examples and past experiences
3. **Procedural Memory** adapts the agent's behavior and instructions

### Example Workflow
1. Agent receives an email about API documentation
2. **Semantic Memory** recalls that Alice is a team member working on authentication
3. **Episodic Memory** finds similar past emails about API docs that were classified as "respond"
4. **Procedural Memory** uses optimized instructions to craft an appropriate response

### Implementation Pattern
```python
# All memory types use the same store with different namespaces
store = InMemoryStore()

# Semantic memory
semantic_namespace = ("email_assistant", "{user_id}", "collection")

# Episodic memory  
episodic_namespace = ("email_assistant", "{user_id}", "examples")

# Procedural memory
procedural_namespace = ("{user_id}",)
```

---

## Technical Implementation

### Memory Store
- **Backend**: `InMemoryStore` from `langgraph.store.memory`
- **Indexing**: OpenAI embeddings for semantic search
- **Organization**: Namespace-based structure for different memory types

### Memory Tools
- **Management**: `create_manage_memory_tool()` for CRUD operations
- **Search**: `create_search_memory_tool()` for retrieval
- **Optimization**: `create_multi_prompt_optimizer()` for procedural updates

### Integration
- **Agent Tools**: Memory tools are available to the agent during execution
- **State Management**: Memory is integrated into the LangGraph state
- **User Context**: Memory is scoped to individual users via `langgraph_user_id`

---

## Best Practices

### When to Use Each Type
- **Semantic Memory**: For facts, preferences, and persistent context
- **Episodic Memory**: For examples, experiences, and learning from feedback
- **Procedural Memory**: For adapting behavior and instructions

### Memory Management
- **Regular Cleanup**: Remove outdated or incorrect memories
- **Namespace Organization**: Use clear, hierarchical namespaces
- **Feedback Integration**: Continuously update based on user input
- **Performance**: Monitor memory size and retrieval performance

### Security Considerations
- **User Isolation**: Ensure memories are properly scoped to users
- **Data Privacy**: Be mindful of what information is stored
- **Access Control**: Implement appropriate permissions for memory access

---

## Future Enhancements

### Potential Improvements
- **Memory Compression**: Summarize and compress old memories
- **Temporal Decay**: Implement forgetting mechanisms for old information
- **Cross-User Learning**: Share anonymized patterns across users
- **Memory Validation**: Verify accuracy of stored information
- **Hierarchical Memory**: Organize memories in a more structured hierarchy

### Advanced Features
- **Memory Consolidation**: Merge related memories
- **Conflict Resolution**: Handle contradictory information
- **Memory Prioritization**: Rank memories by importance
- **Contextual Retrieval**: Improve relevance of memory search 