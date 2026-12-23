# Agentic AI Learning Plan

## Phase 1 — Agent engineering fundamentals

Build agents without hiding behind frameworks.
- Understand LLM APIs, messages, tokens and context windows.
- Understand tool/function calling.
- Learn structured outputs and Pydantic.
- Improve your existing Ollama agent.
- Add multiple tools, error handling and execution limits.
- Understand state, memory and the difference between an agent and a deterministic workflow.
Deliverable: A Python agent that can plan and execute multi-step tasks using controlled tools.

## Phase 2 — Agent orchestration

Learn LangGraph.
- Nodes, edges and conditional routing.
- Shared state.
- Tool nodes.
- Checkpointing and persistence.
- Human-in-the-loop approval.
- Failure recovery.
Deliverable: A stateful agent that can pause, resume and recover from failures.

## Phase 3 — RAG and knowledge systems

Make agents work with real information.
- Document ingestion.
- Chunking and embeddings.
- Vector search.
- Metadata filtering.
- Retrieval quality.
- Citations and source-grounded responses.
Deliverable: A document intelligence agent that can search company documentation and answer questions with references.

## Phase 4 — Real software engineering 

**(Already know most of the stacks)**

Turn the agent into a backend application.
- FastAPI.
- REST endpoints.
- Authentication and authorisation.
- PostgreSQL.
- Background tasks.
- Docker and environment configuration.
- Logging and automated testing.
Deliverable: A deployable AI backend with a proper API.

## Phase 5 — Production agent systems

Learn what makes agents production-worthy.
- MCP servers and clients.
- Tool permissions and security.
- Prompt injection prevention.
- Agent evaluation.
- Tracing and observability.
- Latency and token optimisation.
- Human approval for sensitive actions.
Deliverable: A complete agentic application with documented architecture, tests, monitoring and deployment instructions.

## Three projects that will make your portfolio interesting

### Project 1: Autonomous IT Support Agent

Imagine an employee submits:

"I cannot access the company's Git repository."

Your agent:
1. Analyses the issue.
2. Retrieves relevant internal documentation.
3. Checks available diagnostic information.
4. Suggests troubleshooting steps.
5. Creates a support ticket if necessary.
6. Requests approval before performing sensitive actions.
Technical skills: LangGraph, RAG, MCP, APIs, PostgreSQL, human-in-the-loop.

### Project 2: AI Software Development Assistant

A developer gives the system a GitHub issue.

Your agent:
1. Understands the issue.
2. Searches the repository.
3. Identifies relevant files.
4. Proposes an implementation plan.
5. Generates a patch.
6. Runs tests in a controlled environment.
7. Presents changes for developer approval.
Technical skills: Git integration, agents, code execution sandboxing, tool calling, testing, MCP.

### Project 3: Business Intelligence Agent

A user asks:

"Why did sales decline last month?"

Your system:
1. Understands the question.
2. Determines which data it needs.
3. Generates a safe SQL query.
4. Executes read-only database queries.
5. Analyses the results.
6. Produces a report with supporting figures.
Technical skills: SQL, agents, tool calling, database integration, validation and structured outputs.

