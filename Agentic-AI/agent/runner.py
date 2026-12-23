from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

load_dotenv()


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

import os

llm = ChatOpenAI(model="gpt-6.3-astra", temperature=0, api_key=os.getenv("OPENAI_API_KEY"))

agent = create_agent(
    model=llm,
    tools=[],
    system_prompt=(
        "You are a research assistant that will help generate a research paper. "
        "Answer the user query and use necessary tools."
    ),
    response_format=ResearchResponse,
)

raw_response = agent.invoke({
    "messages": [{"role": "user", "content": "What is the capital of France?"}]
})

# Access the validated ResearchResponse object directly:
structured_data: ResearchResponse = raw_response["structured_response"]
print(structured_data)
