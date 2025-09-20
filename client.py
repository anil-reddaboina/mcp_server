from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()
import asyncio
import os
os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

async def main():
    connections_config = {
        "calculator": {
            "command": "python",
            "args": ["calculator.py"],
            "transport": "stdio"
        },
        "weather": {
            "url": "http://localhost:8000/mcp",
            "transport": "streamable_http"
        }
    }

    client = MultiServerMCPClient(connections_config)
    
    tools = await client.get_tools()
    print(f"Available tools: {[tool.name for tool in tools]}")
    print("=" * 50)
        
    model = ChatGroq(model="deepseek-r1-distill-llama-70b", temperature=0)
    agent = create_react_agent(model, tools)
    
    # Test 1: Simple calculator
    print("\n🔢 Test 1: Simple Calculator")
    print("Query: What is 5 + 3?")
    math_response = await agent.ainvoke(
        {"messages": [{"role" : "user", "content": "What is 5 + 3?"} ]},
        config={"recursion_limit": 10}
    )
    print(f"Result: {math_response['messages'][-1].content}")
    
    # Test 2: Weather information
    print("\n🌤️  Test 2: Weather Information")
    print("Query: What's the weather in Paris?")
    weather_response = await agent.ainvoke(
        {"messages": [{"role" : "user", "content": "What's the weather in Paris?"} ]},
        config={"recursion_limit": 10}
    )
    print(f"Result: {weather_response['messages'][-1].content}")
    
    # Test 3: Complex calculation
    print("\n🧮 Test 3: Complex Calculation")
    print("Query: Calculate 10 * 5 + 3")
    complex_response = await agent.ainvoke(
        {"messages": [{"role" : "user", "content": "Calculate 10 * 5 + 3"} ]},
        config={"recursion_limit": 10}
    )
    print(f"Result: {complex_response['messages'][-1].content}")
    
    # Test 4: Multiple weather cities
    print("\n🌍 Test 4: Multiple Cities Weather")
    print("Query: What's the weather in Tokyo?")
    tokyo_response = await agent.ainvoke(
        {"messages": [{"role" : "user", "content": "What's the weather in Tokyo?"} ]},
        config={"recursion_limit": 10}
    )
    print(f"Result: {tokyo_response['messages'][-1].content}")
    
    print("\n" + "=" * 50)
    print("✅ All tests completed successfully!")


asyncio.run(main())

