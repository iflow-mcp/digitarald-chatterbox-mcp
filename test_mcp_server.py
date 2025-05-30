#!/usr/bin/env python3
"""
Test script for the simplified Chatterbox TTS MCP Server
"""

import asyncio
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import TextContent
from pydantic import AnyUrl


def print_content(content):
    """Helper function to print different types of content."""
    if isinstance(content, TextContent):
        print(f"  {content.text}")
    elif hasattr(content, 'text'):
        print(f"  {content.text}")
    else:
        print(f"  {str(content)}")


def print_message_content(message):
    """Helper function to print message content."""
    if hasattr(message, 'content'):
        if isinstance(message.content, TextContent):
            print(f"  {message.content.text}")
        elif hasattr(message.content, 'text'):
            print(f"  {message.content.text}")
        else:
            print(f"  {str(message.content)}")
    else:
        print(f"  {str(message)}")


async def test_chatterbox_mcp():
    """Test the simplified Chatterbox TTS MCP server."""
    print("🎤 Testing Simplified Chatterbox TTS MCP Server...")
    
    # Create server parameters for stdio connection
    server_params = StdioServerParameters(
        command="/Users/digitarald/chatterbox-mcp/.venv/bin/python",
        args=["chatterbox_mcp_server.py"],
        env=None,
    )
    
    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                # Initialize the connection
                await session.initialize()
                print("✅ Connected to MCP server")
                
                # List available tools
                tools = await session.list_tools()
                print(f"🛠️  Found {len(tools.tools)} tools:")
                for tool in tools.tools:
                    print(f"  - {tool.name}: {tool.description}")
                
                # List available resources
                resources = await session.list_resources()
                print(f"📚 Found {len(resources.resources)} resources:")
                for resource in resources.resources:
                    print(f"  - {resource.name}: {resource.description}")
                
                # List available prompts
                prompts = await session.list_prompts()
                print(f"💬 Found {len(prompts.prompts)} prompts:")
                for prompt in prompts.prompts:
                    print(f"  - {prompt.name}: {prompt.description}")
                
                # Test welcome demo prompt
                print("\n💬 Testing welcome demo prompt...")
                welcome_prompt = await session.get_prompt("welcome_demo")
                print("✅ Welcome demo prompt:")
                for message in welcome_prompt.messages:
                    print_message_content(message)
                
                # Test model info resource
                print("\n📊 Testing model info resource...")
                model_info = await session.read_resource(AnyUrl("chatterbox://model-info"))
                print("✅ Model info:")
                for content in model_info.contents:
                    print_content(content)
                
                # Test speech generation and playback
                print("\n🎤 Testing speech generation and playback...")
                print("Note: This will load the model (may take some time) and play audio...")
                
                result = await session.call_tool("speak", {
                    "text": "Hello! This is a test of the simplified Chatterbox TTS MCP server. The model loads automatically and plays the speech when ready."
                })
                
                print("\n✅ Speech generation result:")
                for content in result.content:
                    print_content(content)
                
                # Test with custom parameters
                print("\n🎭 Testing with custom expressiveness...")
                result = await session.call_tool("speak", {
                    "text": "This is very exciting news!",
                    "exaggeration": 0.8
                })
                
                print("✅ Expressive speech result:")
                for content in result.content:
                    print_content(content)
                
                print("\n🎉 All tests completed successfully!")
                
    except Exception as e:
        print(f"❌ Error testing MCP server: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(test_chatterbox_mcp())
