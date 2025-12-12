#!/usr/bin/env python3
"""
Example usage of the Devstral-2 API server.

Make sure the server is running first:
    python server.py
"""

from openai import OpenAI
import json

def main():
    # Initialize OpenAI client pointing to local vLLM server
    client = OpenAI(
        api_key="not-needed",
        base_url="http://localhost:7070/v1",
    )
    
    print("=" * 60)
    print("Devstral-2 API Client Example")
    print("=" * 60)
    
    # Example 1: Simple chat completion
    print("\n[Example 1] Simple question:")
    print("-" * 40)
    
    response = client.chat.completions.create(
        model="mistralai/Devstral-2-123B-Instruct-2512",
        messages=[
            {"role": "user", "content": "Explain Python in one sentence"}
        ],
        temperature=0.7,
        max_tokens=100,
    )
    
    print("Q: Explain Python in one sentence")
    print(f"A: {response.choices[0].message.content}")
    print(f"\nTokens used: {response.usage.total_tokens}")
    
    
    # Example 2: Multi-turn conversation
    print("\n[Example 2] Multi-turn conversation:")
    print("-" * 40)
    
    messages = [
        {"role": "user", "content": "What is machine learning?"},
        {"role": "assistant", "content": "Machine learning is a subset of artificial intelligence that focuses on enabling computers to learn patterns from data and make predictions or decisions without being explicitly programmed."},
        {"role": "user", "content": "What are its applications?"}
    ]
    
    response = client.chat.completions.create(
        model="mistralai/Devstral-2-123B-Instruct-2512",
        messages=messages,
        temperature=0.7,
        max_tokens=200,
    )
    
    print("Previous context established...")
    print("Q: What are its applications?")
    print(f"A: {response.choices[0].message.content}")
    
    
    # Example 3: Code generation (what Devstral excels at)
    print("\n[Example 3] Code generation (Devstral's specialty):")
    print("-" * 40)
    
    response = client.chat.completions.create(
        model="mistralai/Devstral-2-123B-Instruct-2512",
        messages=[
            {"role": "user", "content": "Write a Python function to calculate fibonacci number at position n"}
        ],
        temperature=0.3,  # Lower temperature for code
        max_tokens=300,
    )
    
    print("Q: Write a Python function to calculate fibonacci number at position n")
    print("A:")
    print(response.choices[0].message.content)
    
    
    # Example 4: System prompt with instructions
    print("\n[Example 4] System prompt for specific behavior:")
    print("-" * 40)
    
    response = client.chat.completions.create(
        model="mistralai/Devstral-2-123B-Instruct-2512",
        messages=[
            {
                "role": "system",
                "content": "You are an expert software engineer specializing in Python. Provide concise, production-ready code."
            },
            {
                "role": "user",
                "content": "Create a decorator for caching function results"
            }
        ],
        temperature=0.5,
        max_tokens=300,
    )
    
    print("System: Expert Python engineer")
    print("Q: Create a decorator for caching function results")
    print("A:")
    print(response.choices[0].message.content)
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except ConnectionRefusedError:
        print("❌ Error: Could not connect to the API server!")
        print("Make sure the server is running:")
        print("  python server.py")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
