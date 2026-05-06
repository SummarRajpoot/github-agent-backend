import os
import json
from typing import Dict, List, Any
from dotenv import load_dotenv
from groq import AsyncGroq

load_dotenv()

# Initialize the async client
client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))

async def generate_summary(profile: dict, repos: list) -> str:
    try:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            return "AI summary unavailable - GROQ_API_KEY not configured."
        
        # We reuse the global async client initialized at the top
        # Prepared data for prompt
        repo_names = [r.get("name", "") for r in repos[:10]]
        languages = list(set([
            r.get("language", "") 
            for r in repos 
            if r.get("language")
        ]))
        
        prompt = f"""Analyze this GitHub profile and write a 3-4 sentence 
professional summary about this developer.

Name: {profile.get('name', profile.get('login', 'Unknown'))}
Bio: {profile.get('bio', 'No bio')}
Location: {profile.get('location', 'Unknown')}
Followers: {profile.get('followers', 0)}
Public Repos: {profile.get('public_repos', 0)}
Top Languages: {', '.join(languages[:5])}
Recent Repos: {', '.join(repo_names[:5])}

Write a professional, insightful summary focusing on their 
tech stack, experience level, and strengths."""

        response = await client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.7,
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Groq API error: {str(e)}")
        return f"AI summary temporarily unavailable. Error: {str(e)}"
