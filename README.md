# Long-Term Agentic Memory with LangGraph

This project demonstrates the progression of an intelligent email assistant using LangGraph, showcasing different types of memory systems and their applications in AI agents.

## Overview

The project consists of 4 lessons that progressively build upon each other, adding more sophisticated memory capabilities:

- **Lesson 2**: Basic email triage and response system
- **Lesson 3**: Adding semantic memory for persistent information
- **Lesson 4**: Adding episodic memory for learning from examples
- **Lesson 5**: Adding procedural memory for self-improvement

## Features

### Lesson 2: Basic Email Triage and Response
- Email classification (respond, ignore, notify)
- Automated email responses
- Calendar management tools
- Basic workflow orchestration with LangGraph

### Lesson 3: Semantic Memory
- Persistent memory storage and retrieval
- Context-aware email processing
- Long-term conversation memory
- Enhanced user experience with memory

### Lesson 4: Episodic Memory
- Few-shot learning from past examples
- Human-in-the-loop feedback integration
- Continuous improvement through experience
- Example-based email classification

### Lesson 5: Procedural Memory
- Dynamic instruction updates
- Multi-prompt optimization
- Self-improving agent behavior
- Adaptive learning from user feedback

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd long-term-agentic-memory-with-langgraph
```

2. Install dependencies:
```bash
uv sync
```

3. Set up environment variables:
```bash
cp env.example .env
# Edit .env with your API keys
```

## Usage

### Run All Lessons
```bash
python main.py
```

### Run Specific Lesson
```bash
python main.py 2  # Run Lesson 2
python main.py 3  # Run Lesson 3
python main.py 4  # Run Lesson 4
python main.py 5  # Run Lesson 5
```

### Run Individual Lesson Files
```bash
python src/lesson2.py
python src/lesson3.py
python src/lesson4.py
python src/lesson5.py
```

## Project Structure

```
long-term-agentic-memory-with-langgraph/
├── main.py                 # Main entry point
├── pyproject.toml          # Project dependencies
├── README.md              # This file
├── env.example            # Environment variables template
└── src/
    ├── lesson2.py         # Basic email triage and response
    ├── lesson3.py         # Semantic memory implementation
    ├── lesson4.py         # Episodic memory with examples
    ├── lesson5.py         # Procedural memory with optimization
    └── prompts.py         # Shared prompt templates
```

## Key Concepts

### TypedDict and Annotated
- `TypedDict` is used for type-safe state management in LangGraph
- `Annotated[list, add_messages]` tells LangGraph how to handle message merging

### Memory Types
1. **Semantic Memory**: Stores facts and information (Lesson 3)
2. **Episodic Memory**: Stores examples and experiences (Lesson 4)
3. **Procedural Memory**: Stores instructions and procedures (Lesson 5)

### LangGraph Components
- `StateGraph`: Defines the workflow structure
- `Command`: Handles routing between nodes
- `add_messages`: Reducer for message handling
- `InMemoryStore`: Storage backend for memory

## Dependencies

- `langgraph`: Workflow orchestration
- `langchain`: LLM integration
- `langmem`: Memory management
- `pydantic`: Data validation
- `typing_extensions`: Type annotations

## Environment Variables

Create a `.env` file with:
```
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

## Examples

### Basic Email Processing (Lesson 2)
```python
from src.lesson2 import email_agent

email_input = {
    "author": "Alice Smith <alice@company.com>",
    "to": "John Doe <john@company.com>",
    "subject": "API Documentation Question",
    "email_thread": "Hi John, I have a question about the API docs..."
}

response = email_agent.invoke({"email_input": email_input})
```


## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Acknowledgments

- LangGraph team for the excellent workflow framework
- LangChain team for the LLM integration tools
- The AI community for inspiration and feedback
