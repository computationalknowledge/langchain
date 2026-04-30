"""
LangChain 2026 Research Agent Lab
Demonstrates: Model-agnostic init, custom tools, external tools, memory, agent loop

From: The Intelligent Design - AI with Peter
Blog: LangChain 2026: From Prompt Wrapper to Agent Engineering Platform

Full lab instructions: 
https://docs.google.com/document/d/1Gves-hIagKFEgtEMjs2tzwMpMSOTUiD-thSkem4EnZ0/edit?usp=sharing 
"""

import os
from typing import Annotated
from dotenv import load_dotenv

# Core LangChain imports
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

# Model provider (swap to langchain_anthropic for Claude)
from langchain_openai import ChatOpenAI

# Agent framework
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load environment variables
load_dotenv()


# =============================================================================
# STEP 1: CUSTOM TOOLS
# =============================================================================

@tool
def calculate(expression: str) -> str:
    """
    Evaluates a mathematical expression and returns the result.
    
    Use this for any arithmetic, algebra, or mathematical computations.
    
    Args:
        expression: A valid Python mathematical expression (e.g., "2**10", "sqrt(144)")
    
    Returns:
        The computed result as a string
    
    Examples:
        - "2 + 2" → "4"
        - "10 * 5" → "50"
        - "2**16" → "65536"
    """
    try:
        # Safe evaluation for math expressions
        import math
        # Add safe math functions to namespace
        safe_namespace = {
            "__builtins__": {},
            "abs": abs, "round": round, "pow": pow,
            "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
            "log": math.log, "exp": math.exp, "pi": math.pi
        }
        result = eval(expression, safe_namespace)
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"


@tool
def create_research_note(topic: str, key_facts: str) -> str:
    """
    Saves a research note about a topic to the agent's long-term memory.
    
    Use this to persist important information discovered during research.
    
    Args:
        topic: The subject of the research note
        key_facts: The important facts to remember
    
    Returns:
        Confirmation message
    """
    # In production, this would write to a vector database
    # For the lab, we'll just acknowledge the save
    return f"✓ Research note saved for '{topic}'. Key facts stored in long-term memory."


# =============================================================================
# STEP 2: EXTERNAL TOOL INTEGRATION (Wikipedia)
# =============================================================================

# Initialize Wikipedia tool
wikipedia_api = WikipediaAPIWrapper(
    top_k_results=2,  # Return top 2 search results
    doc_content_chars_max=500  # Limit content length
)
wikipedia_tool = WikipediaQueryRun(api_wrapper=wikipedia_api)

# Assemble toolkit
tools = [calculate, create_research_note, wikipedia_tool]


# =============================================================================
# STEP 3: MODEL INITIALIZATION (Model-Agnostic)
# =============================================================================

def initialize_model(provider="openai", model_name=None):
    """
    Initialize a model with the unified LangChain interface.
    
    This demonstrates model-agnostic orchestration. Same agent logic
    works with OpenAI, Anthropic, Google, or open-source models.
    """
    if provider == "openai":
        model_name = model_name or "gpt-4"
        return ChatOpenAI(
            model=model_name,
            temperature=0,  # Deterministic for consistent tool use
            streaming=True
        )
    elif provider == "anthropic":
        # Uncomment if using Anthropic:
        # from langchain_anthropic import ChatAnthropic
        # model_name = model_name or "claude-opus-4"
        # return ChatAnthropic(model=model_name, temperature=0)
        raise NotImplementedError("Install langchain-anthropic to use this provider")
    else:
        raise ValueError(f"Unknown provider: {provider}")


# =============================================================================
# STEP 4: AGENT CONFIGURATION WITH MEMORY
# =============================================================================

# System prompt defines agent behavior
SYSTEM_PROMPT = """You are a research assistant with access to calculation tools and Wikipedia.

Your capabilities:
- Perform mathematical calculations using the 'calculate' tool
- Search Wikipedia for factual information using the 'Wikipedia' tool  
- Save important research findings using 'create_research_note'

Guidelines:
- Always think step-by-step before acting
- Use tools when appropriate rather than guessing
- Cite sources when referencing Wikipedia information
- Be concise but thorough in your responses

Remember: You're helping users learn and research. Be accurate, helpful, and educational."""

# Create prompt template with memory placeholder
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


# =============================================================================
# STEP 5: AGENT CONSTRUCTION AND EXECUTION
# =============================================================================

def create_research_agent():
    """Build the agent with model, tools, and memory."""
    
    # Initialize model (swap provider here for different models)
    model = initialize_model(provider="openai", model_name="gpt-4")
    
    # Create the agent
    agent = create_tool_calling_agent(
        llm=model,
        tools=tools,
        prompt=prompt
    )
    
    # Wrap in executor for handling the execution loop
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,  # Shows tool calls and reasoning
        handle_parsing_errors=True,
        max_iterations=10  # Prevent infinite loops
    )
    
    return agent_executor


def run_interactive_session():
    """
    Run an interactive session with the agent.
    Demonstrates conversational memory and multi-turn interactions.
    """
    print("=" * 70)
    print("🤖 LangChain 2026 Research Agent Lab")
    print("=" * 70)
    print("\nInitializing agent with tools: calculate, Wikipedia, research notes")
    print("Type 'quit' to exit\n")
    
    agent = create_research_agent()
    chat_history = []  # Stores conversation history (memory)
    
    while True:
        user_input = input("\n👤 You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n✨ Session ended. Check the output above to see tool calls!\n")
            break
        
        if not user_input:
            continue
        
        print("\n🔧 Agent thinking...\n")
        
        try:
            # Invoke agent with input and memory
            response = agent.invoke({
                "input": user_input,
                "chat_history": chat_history
            })
            
            # Extract response
            output = response.get("output", "No response generated.")
            
            print(f"\n🤖 Agent: {output}\n")
            print("-" * 70)
            
            # Update memory
            chat_history.append(HumanMessage(content=user_input))
            chat_history.append(AIMessage(content=output))
            
        except Exception as e:
            print(f"\n❌ Error: {str(e)}\n")


def run_example_queries():
    """
    Run pre-defined queries to demonstrate capabilities.
    Use this to see the agent in action without manual input.
    """
    print("=" * 70)
    print("🧪 Running Example Queries")
    print("=" * 70)
    
    agent = create_research_agent()
    chat_history = []
    
    # Example queries that demonstrate different tools
    queries = [
        "What is 2 to the power of 16?",
        "Who was Alan Turing and what did he contribute to computer science?",
        "Create a research note about Alan Turing: British mathematician, Turing machine, Enigma code-breaker, father of computer science",
        "What's the square root of 144 multiplied by 5?"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n\n{'='*70}")
        print(f"Query {i}: {query}")
        print('='*70)
        
        try:
            response = agent.invoke({
                "input": query,
                "chat_history": chat_history
            })
            
            output = response.get("output", "No response")
            print(f"\n🤖 Response: {output}\n")
            
            # Update memory
            chat_history.append(HumanMessage(content=query))
            chat_history.append(AIMessage(content=output))
            
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    import sys
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not found in environment")
        print("Create a .env file with: OPENAI_API_KEY=your_key_here")
        sys.exit(1)
    
    # Choose mode
    print("\nSelect mode:")
    print("1. Interactive session (manual input)")
    print("2. Example queries (automated demo)")
    
    choice = input("\nEnter 1 or 2: ").strip()
    
    if choice == "1":
        run_interactive_session()
    elif choice == "2":
        run_example_queries()
    else:
        print("Invalid choice. Running example queries...")
        run_example_queries()
