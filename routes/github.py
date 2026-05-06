from fastapi import APIRouter, HTTPException
from services import github_service, ai_service, score_service
import asyncio
import httpx
import base64
import json
import os
import re
from datetime import datetime
from groq import AsyncGroq

router = APIRouter()

CODE_EXTENSIONS = {'.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.go', '.rs'}
MAX_FILES = 5

async def _fetch_file_content(client: httpx.AsyncClient, username: str, repo_name: str, path: str, headers: dict) -> dict | None:
    try:
        url = f"https://api.github.com/repos/{username}/{repo_name}/contents/{path}"
        resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return None
        data = resp.json()
        content_b64 = data.get("content", "")
        decoded = base64.b64decode(content_b64).decode("utf-8", errors="replace")
        return {"path": path, "content": decoded[:3000]}  # cap per-file content
    except Exception:
        return None

@router.post("/{username}/repo/{repo_name}/review")
async def review_repo_code(username: str, repo_name: str):
    """
    Fetch up to 5 code files from a GitHub repo and run an AI code review via Groq.
    """
    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github+json"}
        if github_token:
            headers["Authorization"] = f"Bearer {github_token}"

        async with httpx.AsyncClient(timeout=20) as client:
            # 1. Fetch the file tree
            tree_url = f"https://api.github.com/repos/{username}/{repo_name}/git/trees/main?recursive=1"
            tree_resp = await client.get(tree_url, headers=headers)
            if tree_resp.status_code == 404:
                # try 'master' branch as fallback
                tree_url = f"https://api.github.com/repos/{username}/{repo_name}/git/trees/master?recursive=1"
                tree_resp = await client.get(tree_url, headers=headers)
            if tree_resp.status_code != 200:
                raise HTTPException(status_code=404, detail="Repository or branch not found")

            tree_data = tree_resp.json()
            blobs = [
                item for item in tree_data.get("tree", [])
                if item.get("type") == "blob"
                and any(item.get("path", "").endswith(ext) for ext in CODE_EXTENSIONS)
            ][:MAX_FILES]

            if not blobs:
                raise HTTPException(status_code=422, detail="No supported code files found in this repository.")

            # 2. Fetch all file contents concurrently
            tasks = [
                _fetch_file_content(client, username, repo_name, blob["path"], headers)
                for blob in blobs
            ]
            results = await asyncio.gather(*tasks)
            files = [r for r in results if r is not None]

        if not files:
            raise HTTPException(status_code=422, detail="Could not read any code files from this repository.")

        # 3. Build the prompt payload
        files_text = "\n\n".join(
            f"### File: {f['path']}\n```\n{f['content']}\n```"
            for f in files
        )

        system_prompt = (
            "You are an expert code reviewer. Analyze this GitHub repository code and provide:\n"
            "1. OVERALL SCORE (0-100)\n"
            "2. CODE QUALITY issues (max 5 bullet points)\n"
            "3. SECURITY issues (max 3 bullet points)\n"
            "4. PERFORMANCE suggestions (max 3 bullet points)\n"
            "5. BEST PRACTICES missing (max 3 bullet points)\n"
            "6. TOP 3 IMPROVEMENTS with code examples\n"
            "Format response as JSON:\n"
            "{\n"
            "  \"score\": number,\n"
            "  \"summary\": string,\n"
            "  \"quality\": string[],\n"
            "  \"security\": string[],\n"
            "  \"performance\": string[],\n"
            "  \"best_practices\": string[],\n"
            "  \"improvements\": [{ \"title\": string, \"description\": string, \"code_example\": string }]\n"
            "}\n"
            "IMPORTANT: Return ONLY the raw JSON object, no markdown fences, no extra text."
        )

        user_content = (
            f"Repository: {username}/{repo_name}\n\n"
            f"Files analyzed ({len(files)}):\n\n{files_text}"
        )

        # 4. Call Groq
        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=2000,
            temperature=0.3,
        )

        raw = response.choices[0].message.content.strip()
        # Strip markdown fences if model wraps anyway
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        review = json.loads(raw)
        return review

    except HTTPException:
        raise
    except json.JSONDecodeError as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI returned invalid JSON: {str(e)}")
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Code Review Error: {str(e)}")


@router.get("/compare")
async def compare_users(u1: str, u2: str):
    """
    Compare two GitHub users and return their combined scores and profiles.
    """
    try:
        data1, data2 = await asyncio.gather(
            github_service.get_full_data(u1),
            github_service.get_full_data(u2)
        )
        
        score1 = score_service.calculate_score(data1["profile"], data1["repos"])
        score2 = score_service.calculate_score(data2["profile"], data2["repos"])
        
        return {
            "user1": {"profile": data1["profile"], "score": score1},
            "user2": {"profile": data2["profile"], "score": score2}
        }
    except HTTPException:
        raise
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="One or more users not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Comparison Error: {str(e)}")


@router.get("/battle")
async def battle_mode(user1: str, user2: str):
    """
    Developer Battle Mode: Compare two users across multiple rounds.
    """
    from datetime import datetime

    async def get_user_battle_data(username: str):
        data = await github_service.get_full_data(username)
        langs = await github_service.get_user_languages(username)
        score = score_service.calculate_score(data["profile"], data["repos"])
        return {**data, "languages": langs, "dev_score": score}

    try:
        u1_data, u2_data = await asyncio.gather(
            get_user_battle_data(user1),
            get_user_battle_data(user2)
        )

        def calc_stats(data):
            profile = data["profile"]
            repos = data["repos"]
            created_at = datetime.strptime(profile["created_at"], "%Y-%m-%dT%H:%M:%SZ")
            age_days = (datetime.now() - created_at).days
            
            stars = sum(r.get("stargazers_count", 0) for r in repos)
            forks = sum(r.get("forks_count", 0) for r in repos)
            
            top_lang = data["languages"].get("top_language", "Unknown")
            if top_lang == "Unknown" and data["languages"].get("languages"):
                 top_lang = data["languages"]["languages"][0]["name"]

            polish = 0
            if profile.get("bio"): polish += 1
            if profile.get("blog"): polish += 1
            if profile.get("avatar_url"): polish += 1
            
            return {
                "total_stars": stars,
                "total_forks": forks,
                "total_commits": profile["public_repos"], # proxy
                "followers": profile["followers"],
                "public_repos": profile["public_repos"],
                "account_age_days": age_days,
                "top_language": top_lang,
                "polish_score": polish,
                "dev_score": data["dev_score"]["total_score"]
            }

        s1 = calc_stats(u1_data)
        s2 = calc_stats(u2_data)

        rounds = [
            ("⭐ Star Power", "total_stars", "Total stars across all repos"),
            ("👥 Social Influence", "followers", "Follower count"),
            ("📦 Repo Arsenal", "public_repos", "Public repository count"),
            ("🔥 Dev Score", "dev_score", "Overall developer quality score"),
            ("⏰ Experience", "account_age_days", "Account age in days"),
            ("🍴 Fork Force", "total_forks", "Times code has been forked"),
            ("👤 Profile Polish", "polish_score", "Completeness of profile")
        ]

        battle_rounds = []
        u1_wins = 0
        u2_wins = 0

        for name, key, desc in rounds:
            v1 = s1[key]
            v2 = s2[key]
            winner = None
            if v1 > v2:
                winner = user1
                u1_wins += 1
            elif v2 > v1:
                winner = user2
                u2_wins += 1
            
            battle_rounds.append({
                "name": name,
                "metric": key,
                "user1_value": v1,
                "user2_value": v2,
                "winner": winner,
                "description": desc
            })

        overall_winner = None
        if u1_wins > u2_wins: overall_winner = user1
        elif u2_wins > u1_wins: overall_winner = user2

        summary = f"Epic battle! {'@' + overall_winner + ' wins' if overall_winner else 'It is a tie'} with a {u1_wins}-{u2_wins} score!"

        return {
            "user1": {"username": user1, "profile": u1_data["profile"], "stats": s1},
            "user2": {"username": user2, "profile": u2_data["profile"], "stats": s2},
            "rounds": battle_rounds,
            "user1_wins": u1_wins,
            "user2_wins": u2_wins,
            "overall_winner": overall_winner,
            "is_tie": u1_wins == u2_wins,
            "winning_margin": f"{u1_wins}-{u2_wins}",
            "battle_summary": summary
        }

    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="One or more users not found")
        raise HTTPException(status_code=500, detail=f"Battle Error: {str(e)}")


from pydantic import BaseModel
from typing import List

class LeaderboardRequest(BaseModel):
    usernames: List[str]

async def compute_leaderboard(usernames: List[str]):
    from datetime import datetime
    
    async def get_entry(username: str):
        data = await github_service.get_full_data(username)
        langs_data = await github_service.get_user_languages(username)
        score_data = score_service.calculate_score(data["profile"], data["repos"])
        
        profile = data["profile"]
        repos = data["repos"]
        
        stars = sum(r.get("stargazers_count", 0) for r in repos)
        forks = sum(r.get("forks_count", 0) for r in repos)
        
        top_lang = "Unknown"
        if langs_data["languages"]:
            top_lang = langs_data["languages"][0]["name"]
            
        created_at = datetime.strptime(profile["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        age_days = (datetime.now() - created_at).days

        return {
            "username": username,
            "name": profile.get("name") or username,
            "avatar_url": profile.get("avatar_url"),
            "dev_score": score_data["total_score"],
            "grade": score_data["grade"],
            "total_stars": stars,
            "total_forks": forks,
            "followers": profile.get("followers", 0),
            "public_repos": profile.get("public_repos", 0),
            "top_language": top_lang,
            "account_age_days": age_days,
            "badge": "⭐ Expert" if score_data["total_score"] > 80 else "📈 Rising"
        }

    user_entries = await asyncio.gather(*[get_entry(u) for u in usernames[:10]])
    
    # Sort by score
    sorted_users = sorted(user_entries, key=lambda x: x["dev_score"], reverse=True)
    
    for i, u in enumerate(sorted_users):
        u["rank"] = i + 1
        u["is_winner"] = (i == 0)
        if i == 0: u["badge"] = "🏆 Legend"

    # Category winners
    categories = {
        "most_stars": max(sorted_users, key=lambda x: x["total_stars"])["username"],
        "most_followers": max(sorted_users, key=lambda x: x["followers"])["username"],
        "most_repos": max(sorted_users, key=lambda x: x["public_repos"])["username"],
        "highest_score": sorted_users[0]["username"],
        "most_experienced": max(sorted_users, key=lambda x: x["account_age_days"])["username"]
    }

    # Fun facts
    facts = []
    if len(sorted_users) > 1:
        top_star = sorted_users[0] # Not necessarily stars winner, but let's find it
        star_winner = max(sorted_users, key=lambda x: x["total_stars"])
        facts.append(f"@{star_winner['username']} has the most stars with {star_winner['total_stars']}!")
        
        lang_counts = {}
        for u in sorted_users:
            lang_counts[u["top_language"]] = lang_counts.get(u["top_language"], 0) + 1
        top_overall_lang = max(lang_counts, key=lang_counts.get)
        facts.append(f"{top_overall_lang} is the most popular language among this group.")

    return {
        "total_users": len(sorted_users),
        "generated_at": datetime.now().isoformat(),
        "leaderboard": sorted_users,
        "categories": categories,
        "fun_facts": facts[:3]
    }

@router.post("/leaderboard")
async def get_custom_leaderboard(req: LeaderboardRequest):
    try:
        if not req.usernames: return {"leaderboard": []}
        return await compute_leaderboard(req.usernames)
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Leaderboard Error: {str(e)}")

@router.get("/leaderboard/preset/{preset_name}")
async def get_preset_leaderboard(preset_name: str):
    presets = {
        "legends": ["torvalds", "gaearon", "yyx990803", "sindresorhus", "tj"],
        "ai_devs": ["karpathy", "huggingface", "openai", "anthropics", "langchain"],
        "pakistani": ["SummarRajpoot", "ranamoeen1", "danishmustafa86"],
        "web_devs": ["addyosmani", "gaearon", "yyx990803", "Rich-Harris", "nicolo-ribaudo"]
    }
    
    if preset_name not in presets:
        raise HTTPException(status_code=404, detail="Preset not found")
        
    try:
        return await compute_leaderboard(presets[preset_name])
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Preset Leaderboard Error: {str(e)}")


@router.get("/trending/developers")
async def get_trending_developers():
    """
    Fetch a curated list of trending developers for the homepage.
    """
    TRENDING_DEVS = [
        ("torvalds", "Linux Creator", "Legends"),
        ("gaearon", "React Core Team", "Web"),
        ("yyx990803", "Vue.js Creator", "Web"),
        ("sindresorhus", "OSS Legend", "Legends"),
        ("addyosmani", "Google Engineer", "Web"),
        ("tj", "Express Creator", "Legends"),
        ("karpathy", "AI Researcher", "AI"),
        ("Rich-Harris", "Svelte Creator", "Web"),
        ("SummarRajpoot", "Full Stack Dev 🇵🇰", "Pakistani"),
        ("ranamoeen1", "Pakistani Dev 🇵🇰", "Pakistani"),
        ("danishmustafa86", "SMIT Mentor 🇵🇰", "Pakistani")
    ]
    
    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Authorization": f"token {github_token}"} if github_token else {}
        
        async with httpx.AsyncClient(timeout=20.0) as client:
            async def fetch_user(username, tag, category):
                r = await client.get(f"https://api.github.com/users/{username}", headers=headers)
                if r.status_code == 200:
                    data = r.json()
                    return {
                        "username": username,
                        "name": data.get("name") or username,
                        "avatar_url": data.get("avatar_url"),
                        "bio": data.get("bio"),
                        "followers": data.get("followers", 0),
                        "public_repos": data.get("public_repos", 0),
                        "location": data.get("location"),
                        "blog": data.get("blog"),
                        "tag": tag,
                        "category": category
                    }
                return None

            tasks = [fetch_user(u, t, c) for u, t, c in TRENDING_DEVS]
            results = await asyncio.gather(*tasks)
            
            # Filter out any None results if some users fail to fetch
            trending = [r for r in results if r]
            
            return {
                "trending": trending,
                "last_updated": datetime.now().isoformat(),
                "total": len(trending)
            }
            
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Trending Developers Error: {str(e)}")


@router.get("/{username}/career-roadmap")
async def get_career_roadmap(username: str):
    """
    Analyze a GitHub profile and generate a personalized career roadmap via Groq AI.
    """
    try:
        # Fetch profile+repos and languages concurrently
        data, languages_data = await asyncio.gather(
            github_service.get_full_data(username),
            github_service.get_user_languages(username)
        )

        profile = data["profile"]
        repos = data["repos"]

        # Trim payload sent to AI – keep it focused
        profile_json = json.dumps({
            "name": profile.get("name"),
            "login": profile.get("login"),
            "bio": profile.get("bio"),
            "public_repos": profile.get("public_repos"),
            "followers": profile.get("followers"),
            "location": profile.get("location"),
            "company": profile.get("company"),
        }, indent=2)

        repos_json = json.dumps([
            {
                "name": r.get("name"),
                "description": r.get("description"),
                "language": r.get("language"),
                "topics": r.get("topics", []),
                "stargazers_count": r.get("stargazers_count"),
                "forks_count": r.get("forks_count"),
            }
            for r in repos[:20]
        ], indent=2)

        top_langs = [l["name"] for l in languages_data.get("languages", [])[:10]]
        languages_json = json.dumps(top_langs, indent=2)

        system_prompt = (
            "You are a senior tech career advisor. Analyze this GitHub profile data and generate "
            "a personalized career roadmap.\n\n"
            f"Profile:\n{profile_json}\n\n"
            f"Repositories:\n{repos_json}\n\n"
            f"Languages:\n{languages_json}\n\n"
            "Generate a career roadmap in this exact JSON format:\n"
            "{\n"
            '  "current_level": "Junior|Mid|Senior",\n'
            '  "current_role": "Frontend Developer|Backend Developer|Full Stack|Data Scientist|DevOps|etc",\n'
            '  "current_skills": ["skill1", "skill2"],\n'
            '  "skill_gaps": ["missing_skill1", "missing_skill2"],\n'
            '  "roadmap": [\n'
            "    {\n"
            '      "phase": 1,\n'
            '      "title": "Phase title",\n'
            '      "duration": "2-3 months",\n'
            '      "skills_to_learn": ["skill1", "skill2"],\n'
            '      "resources": ["resource1", "resource2"],\n'
            '      "milestone": "What you can build after this phase",\n'
            '      "priority": "high|medium|low"\n'
            "    }\n"
            "  ],\n"
            '  "dream_roles": [\n'
            "    {\n"
            '      "title": "Senior Full Stack Developer",\n'
            '      "company_type": "Startup|FAANG|Remote",\n'
            '      "match_percentage": 65,\n'
            '      "missing_skills": ["skill1", "skill2"],\n'
            '      "time_to_ready": "6 months"\n'
            "    }\n"
            "  ],\n"
            '  "immediate_action": "Single most important thing to do this week",\n'
            '  "strength_summary": "What this developer is already great at"\n'
            "}\n"
            "Return ONLY valid JSON, no extra text."
        )

        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Generate the career roadmap for GitHub user: {username}"},
            ],
            max_tokens=2500,
            temperature=0.4,
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        roadmap = json.loads(raw)
        return roadmap

    except HTTPException:
        raise
    except json.JSONDecodeError as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI returned invalid JSON: {str(e)}")
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Career Roadmap Error: {str(e)}")


@router.get("/{username}/job-match")
async def get_job_match(username: str):
    """
    Analyze a GitHub profile and calculate job match scores via Groq AI.
    """
    try:
        # Fetch profile+repos and languages concurrently
        data, languages_data = await asyncio.gather(
            github_service.get_full_data(username),
            github_service.get_user_languages(username)
        )

        profile = data["profile"]
        repos = data["repos"]

        profile_json = json.dumps({
            "name": profile.get("name"),
            "login": profile.get("login"),
            "bio": profile.get("bio"),
            "public_repos": profile.get("public_repos"),
            "followers": profile.get("followers"),
            "location": profile.get("location"),
            "company": profile.get("company"),
        }, indent=2)

        repos_json = json.dumps([
            {
                "name": r.get("name"),
                "description": r.get("description"),
                "language": r.get("language"),
                "topics": r.get("topics", []),
                "stargazers_count": r.get("stargazers_count"),
                "forks_count": r.get("forks_count"),
            }
            for r in repos[:15]
        ], indent=2)

        top_langs = [l["name"] for l in languages_data.get("languages", [])[:10]]
        languages_json = json.dumps(top_langs, indent=2)

        system_prompt = (
            "You are a technical recruiter at top tech companies.\n"
            "Analyze this GitHub profile and calculate job match scores.\n\n"
            f"Profile: {profile_json}\n"
            f"Repositories: {repos_json}\n"
            f"Languages: {languages_json}\n\n"
            "Return ONLY this exact JSON:\n"
            "{\n"
            '  "overall_readiness": 0-100,\n'
            '  "experience_level": "Intern|Junior|Mid|Senior|Staff",\n'
            '  "primary_role": "Frontend|Backend|Full Stack|DevOps|Data Science|Mobile",\n'
            '  "companies": [\n'
            "    {\n"
            '      "name": "Google",\n'
            '      "logo_emoji": "🔍",\n'
            '      "match_score": 0-100,\n'
            '      "color": "#4285F4",\n'
            '      "required_skills": ["Python", "Algorithms", "System Design"],\n'
            '      "you_have": ["Python"],\n'
            '      "you_need": ["Algorithms", "System Design"],\n'
            '      "verdict": "Not Ready|Almost There|Ready to Apply|Strong Match",\n'
            '      "tip": "One specific actionable tip to improve match"\n'
            "    },\n"
            "    {\n"
            '      "name": "Meta",\n'
            '      "logo_emoji": "👥",\n'
            '      "match_score": 0-100,\n'
            '      "color": "#0866FF",\n'
            '      "required_skills": ["React", "JavaScript", "System Design"],\n'
            '      "you_have": ["React"],\n'
            '      "you_need": ["System Design"],\n'
            '      "verdict": "Almost There",\n'
            '      "tip": "Improve System Design on large scale apps"\n'
            "    },\n"
            "    {\n"
            '      "name": "Amazon",\n'
            '      "logo_emoji": "📦",\n'
            '      "match_score": 0-100,\n'
            '      "color": "#FF9900",\n'
            '      "required_skills": ["Java", "AWS", "Distributed Systems"],\n'
            '      "you_have": ["Java"],\n'
            '      "you_need": ["AWS"],\n'
            '      "verdict": "Ready to Apply",\n'
            '      "tip": "Get AWS certified"\n'
            "    },\n"
            "    {\n"
            '      "name": "Microsoft",\n'
            '      "logo_emoji": "🪟",\n'
            '      "match_score": 0-100,\n'
            '      "color": "#00A4EF",\n'
            '      "required_skills": ["C#", ".NET", "Azure"],\n'
            '      "you_have": ["C#"],\n'
            '      "you_need": [".NET"],\n'
            '      "verdict": "Almost There",\n'
            '      "tip": "Deep dive into .NET framework"\n'
            "    },\n"
            "    {\n"
            '      "name": "Apple",\n'
            '      "logo_emoji": "🍎",\n'
            '      "match_score": 0-100,\n'
            '      "color": "#555555",\n'
            '      "required_skills": ["Swift", "Objective-C", "iOS"],\n'
            '      "you_have": ["iOS"],\n'
            '      "you_need": ["Swift"],\n'
            '      "verdict": "Not Ready",\n'
            '      "tip": "Learn Swift modern syntax"\n'
            "    },\n"
            "    {\n"
            '      "name": "Startup",\n'
            '      "logo_emoji": "🚀",\n'
            '      "match_score": 0-100,\n'
            '      "color": "#39d353",\n'
            '      "required_skills": ["Full Stack", "Problem Solving", "Speed"],\n'
            '      "you_have": ["Problem Solving"],\n'
            '      "you_need": ["Agile Methods"],\n'
            '      "verdict": "Strong Match",\n'
            '      "tip": "Build a fast MVP and showcase it"\n'
            "    }\n"
            "  ],\n"
            '  "best_match": "Company name with highest score",\n'
            '  "interview_ready": true,\n'
            '  "portfolio_score": 0-100,\n'
            '  "github_impression": "What a recruiter thinks in first 10 seconds",\n'
            '  "quick_wins": ["Thing 1 to do this week", "Thing 2", "Thing 3"]\n'
            "}"
        )

        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Generate the job match scores for GitHub user: {username}"},
            ],
            max_tokens=2500,
            temperature=0.3,
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        match_data = json.loads(raw)
        return match_data

    except HTTPException:
        raise
    except json.JSONDecodeError as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI returned invalid JSON: {str(e)}")
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Job Match Error: {str(e)}")


CATEGORIES = {
  "Frontend": ["react", "vue", "angular", "next", "nuxt", "tailwind", 
               "bootstrap", "sass", "webpack", "vite", "svelte", "framer-motion"],
  "Backend": ["fastapi", "express", "django", "flask", "spring", 
              "rails", "gin", "fiber", "nestjs", "hono", "laravel"],
  "Database": ["prisma", "sqlalchemy", "mongoose", "sequelize", 
               "typeorm", "redis", "supabase", "firebase", "postgrest", "mongodb", "pg"],
  "Testing": ["jest", "pytest", "mocha", "cypress", "playwright", 
              "vitest", "unittest", "testing-library"],
  "AI/ML": ["tensorflow", "pytorch", "sklearn", "groq", "openai", 
            "anthropic", "langchain", "transformers", "numpy", "pandas", "scipy"],
  "DevOps": ["docker", "kubernetes", "nginx", "pm2", "gunicorn", "terraform", "ansible"],
  "Utility": ["axios", "lodash", "moment", "dotenv", "pydantic",
              "zod", "yup", "dayjs", "chalk", "uuid"]
}

@router.get("/{username}/dependencies")
async def get_dependencies(username: str):
    """
    Analyze dependencies across all user repositories.
    """
    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github.v3+json"}
        if github_token:
            headers["Authorization"] = f"Bearer {github_token}"

        async with httpx.AsyncClient(timeout=30) as client:
            # 1. Fetch repos
            repos_resp = await client.get(
                f"https://api.github.com/users/{username}/repos",
                headers=headers,
                params={"per_page": 50, "sort": "updated"}
            )
            if repos_resp.status_code == 404:
                raise HTTPException(status_code=404, detail="GitHub user not found")
            if repos_resp.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to fetch repositories")
            repos = repos_resp.json()

            # 2. Files to check
            files_to_check = [
                ("package.json", "npm"),
                ("requirements.txt", "pip"),
                ("Pipfile", "pip"),
                ("pom.xml", "maven"),
                ("build.gradle", "gradle"),
                ("Gemfile", "gem"),
                ("composer.json", "php"),
                ("go.mod", "go"),
                ("pubspec.yaml", "dart")
            ]

            dependency_counts = {} # {name: {count: 0, type: "", repos: []}}

            async def fetch_dep_file(repo_name: str, filename: str, ecosystem: str):
                try:
                    url = f"https://api.github.com/repos/{username}/{repo_name}/contents/{filename}"
                    r = await client.get(url, headers=headers)
                    if r.status_code == 200:
                        content_data = r.json()
                        raw_content = base64.b64decode(content_data["content"]).decode("utf-8")
                        return {"repo": repo_name, "filename": filename, "ecosystem": ecosystem, "content": raw_content}
                except Exception:
                    pass
                return None

            # Create list of tasks for all files in all repos
            tasks = []
            for repo in repos:
                if repo.get("fork"): continue
                for filename, ecosystem in files_to_check:
                    tasks.append(fetch_dep_file(repo["name"], filename, ecosystem))

            results = await asyncio.gather(*tasks)
            valid_results = [r for r in results if r]

            # 3. Parse contents
            for res in valid_results:
                repo = res["repo"]
                eco = res["ecosystem"]
                content = res["content"]
                filename = res["filename"]

                deps_found = []

                if filename == "package.json":
                    try:
                        p = json.loads(content)
                        d = p.get("dependencies", {})
                        dv = p.get("devDependencies", {})
                        deps_found.extend(list(d.keys()))
                        deps_found.extend(list(dv.keys()))
                    except: pass
                
                elif filename == "requirements.txt":
                    lines = content.split("\n")
                    for line in lines:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            name = re.split(r"==|>=|<=|>|<|~=", line)[0].strip()
                            if name: deps_found.append(name)

                elif eco == "go": # go.mod
                    lines = content.split("\n")
                    for line in lines:
                        line = line.strip()
                        if line.startswith("require ("):
                            continue
                        if line.startswith("require") or line.startswith("\t"):
                            parts = line.replace("require", "").strip().split()
                            if parts: deps_found.append(parts[0])

                elif eco == "gem": # Gemfile
                    lines = content.split("\n")
                    for line in lines:
                        line = line.strip()
                        if line.startswith("gem "):
                            parts = line.split("'") if "'" in line else line.split('"')
                            if len(parts) > 1: deps_found.append(parts[1])

                else:
                    # Basic line analysis for others
                    lines = content.split("\n")
                    for line in lines:
                        line = line.strip()
                        if eco == "php" and '"' in line and ":" in line: # composer.json
                            try:
                                pj = json.loads(content)
                                deps_found.extend(list(pj.get("require", {}).keys()))
                            except: pass
                            break

                # dedupe per repo
                for dname in set(deps_found):
                    dname = dname.lower().strip()
                    if dname not in dependency_counts:
                        dependency_counts[dname] = {"count": 0, "type": eco, "repos": []}
                    dependency_counts[dname]["count"] += 1
                    if repo not in dependency_counts[dname]["repos"]:
                        dependency_counts[dname]["repos"].append(repo)

            # 4. Categorize and finalize
            top_deps = []
            by_cat = {cat: [] for cat in CATEGORIES.keys()}
            eco_breakdown = {"npm": 0, "pip": 0, "other": 0}

            for name, info in dependency_counts.items():
                cat = "Other"
                for cname, keywords in CATEGORIES.items():
                    if any(kw in name for kw in keywords):
                        cat = cname
                        by_cat[cname].append(name)
                        break
                
                top_deps.append({
                    "name": name,
                    "count": info["count"],
                    "type": info["type"],
                    "category": cat,
                    "repos": info["repos"]
                })

                if info["type"] in eco_breakdown:
                    eco_breakdown[info["type"]] += 1
                else:
                    eco_breakdown["other"] += 1

            top_deps.sort(key=lambda x: x["count"], reverse=True)
            top_30 = top_deps[:30]

            # Ecosystem logic
            counts = [eco_breakdown["npm"], eco_breakdown["pip"], eco_breakdown["other"]]
            ecosystem = "Mixed"
            if counts[0] > counts[1] + counts[2]: ecosystem = "JavaScript"
            elif counts[1] > counts[0] + counts[2]: ecosystem = "Python"
            elif counts[1] == 0 and counts[0] == 0 and counts[2] > 0: ecosystem = "Other"

            return {
                "total_repos_analyzed": len([r for r in repos if not r.get("fork")]),
                "total_unique_deps": len(dependency_counts),
                "ecosystem": ecosystem,
                "top_dependencies": top_30,
                "by_category": by_cat,
                "ecosystem_breakdown": eco_breakdown
            }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Dependency Analysis Error: {str(e)}")


@router.get("/{username}/code-quality")
async def get_code_quality(username: str):
    """
    Analyze code quality indicators across all user repositories.
    """
    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github.v3+json"}
        if github_token:
            headers["Authorization"] = f"Bearer {github_token}"

        async with httpx.AsyncClient(timeout=30) as client:
            # 1. Fetch repos
            repos_resp = await client.get(
                f"https://api.github.com/users/{username}/repos",
                headers=headers,
                params={"per_page": 50, "sort": "updated"}
            )
            if repos_resp.status_code == 404:
                raise HTTPException(status_code=404, detail="GitHub user not found")
            if repos_resp.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to fetch repositories")
            repos = [r for r in repos_resp.json() if not r.get("fork")]
            
            if not repos:
                return {
                    "overall_score": 0, "grade": "F", "total_repos_analyzed": 0,
                    "category_scores": {}, "best_repo": None, "worst_repo": None,
                    "repo_scores": [], "quick_fixes": ["Create your first repository!"],
                    "industry_comparison": "N/A"
                }

            # 2. Files/Paths to check for each repo
            # We'll use the recursive tree for each repo to get all paths in one call
            async def analyze_repo(repo):
                name = repo["name"]
                try:
                    # Get root contents
                    url = f"https://api.github.com/repos/{username}/{name}/contents/"
                    r = await client.get(url, headers=headers)
                    if r.status_code != 200: return None
                    
                    root_files = [f["name"].lower() for f in r.json()]
                    
                    # Points state
                    doc_pts = 0
                    test_pts = 0
                    struct_pts = 0
                    hygiene_pts = 0
                    
                    indicators = {
                        "has_readme": False, "has_tests": False, "has_license": False, 
                        "has_gitignore": False, "has_cicd": False, "readme_size": 0
                    }

                    # Documentation (30)
                    if "readme.md" in root_files:
                        doc_pts += 10
                        indicators["has_readme"] = True
                        # Check size
                        try:
                            ru = f"https://api.github.com/repos/{username}/{name}/contents/README.md"
                            rr = await client.get(ru, headers=headers)
                            if rr.status_code == 200:
                                rjson = rr.json()
                                size = rjson.get("size", 0)
                                indicators["readme_size"] = size
                                if size > 500: doc_pts += 5
                                content = base64.b64decode(rjson["content"]).decode("utf-8")
                                if "![" in content or "https://img.shields.io" in content:
                                    doc_pts += 5
                        except: pass
                    
                    if "contributing.md" in root_files: doc_pts += 5
                    if "docs" in root_files: doc_pts += 5

                    # Testing (25)
                    test_indicators = ["tests", "__tests__", "test", "spec"]
                    if any(ti in root_files for ti in test_indicators):
                        test_pts += 10
                        indicators["has_tests"] = True
                    
                    if any(f.endswith((".test.js", ".spec.ts", "test_.py", "_test.go")) for f in root_files):
                        test_pts += 8
                        indicators["has_tests"] = True
                    
                    if any(f in ["pytest.ini", "jest.config.js", "vitest.config.ts"] for f in root_files):
                        test_pts += 4
                    
                    if any("coverage" in f for f in root_files): test_pts += 3

                    # Project Structure (25)
                    if ".gitignore" in root_files:
                        struct_pts += 8
                        indicators["has_gitignore"] = True
                    if "license" in root_files or "license.md" in root_files or "copying" in root_files:
                        struct_pts += 7
                        indicators["has_license"] = True
                    if ".env.example" in root_files: struct_pts += 5
                    if "package.json" in root_files or "requirements.txt" in root_files or "go.mod" in root_files:
                        struct_pts += 5

                    # Code Hygiene (20)
                    if any(f in [".eslintrc", ".eslintrc.json", ".pylintrc", "pyproject.toml"] for f in root_files):
                        hygiene_pts += 6
                    if ".prettierrc" in root_files or "prettier.config.js" in root_files:
                        hygiene_pts += 4
                    if ".github" in root_files:
                        # Check for workflows
                        wurl = f"https://api.github.com/repos/{username}/{name}/contents/.github/workflows"
                        wr = await client.get(wurl, headers=headers)
                        if wr.status_code == 200:
                            hygiene_pts += 6
                            indicators["has_cicd"] = True
                    if "dockerfile" in root_files: hygiene_pts += 4

                    total_score = doc_pts + test_pts + struct_pts + hygiene_pts
                    grade = "F"
                    if total_score >= 90: grade = "A+"
                    elif total_score >= 80: grade = "A"
                    elif total_score >= 70: grade = "B"
                    elif total_score >= 60: grade = "C"
                    elif total_score >= 40: grade = "D"

                    return {
                        "name": name,
                        "score": total_score,
                        "grade": grade,
                        "documentation": doc_pts,
                        "testing": test_pts,
                        "structure": struct_pts,
                        "hygiene": hygiene_pts,
                        **indicators
                    }
                except:
                    return None

            analyzed_repos = await asyncio.gather(*[analyze_repo(r) for r in repos[:15]]) # Limit to 15 for speed
            valid_repos = [r for r in analyzed_repos if r]

            # 3. Aggregate
            total_score = sum(r["score"] for r in valid_repos)
            count = len(valid_repos)
            avg_score = round(total_score / count) if count > 0 else 0
            
            cat_sums = {"doc": 0, "test": 0, "struct": 0, "hyg": 0}
            for r in valid_repos:
                cat_sums["doc"] += r["documentation"]
                cat_sums["test"] += r["testing"]
                cat_sums["struct"] += r["structure"]
                cat_sums["hyg"] += r["hygiene"]
            
            category_scores = {
                "documentation": {
                    "score": round(cat_sums["doc"] / count) if count > 0 else 0,
                    "max": 30,
                    "percentage": round((cat_sums["doc"] / (count * 30)) * 100) if count > 0 else 0,
                    "details": [
                        f"README.md found in {sum(1 for r in valid_repos if r['has_readme'])}/{count} repos",
                        f"License missing in {sum(1 for r in valid_repos if not r['has_license'])}/{count} repos"
                    ]
                },
                "testing": {
                    "score": round(cat_sums["test"] / count) if count > 0 else 0,
                    "max": 25,
                    "percentage": round((cat_sums["test"] / (count * 25)) * 100) if count > 0 else 0,
                    "details": [
                        f"Test files detected in {sum(1 for r in valid_repos if r['has_tests'])}/{count} repos",
                        f"CI/CD workflows used in {sum(1 for r in valid_repos if r['has_cicd'])}/{count} projects"
                    ]
                },
                "project_structure": {
                    "score": round(cat_sums["struct"] / count) if count > 0 else 0,
                    "max": 25,
                    "percentage": round((cat_sums["struct"] / (count * 25)) * 100) if count > 0 else 0,
                    "details": [
                        f".gitignore present in {sum(1 for r in valid_repos if r['has_gitignore'])}/{count} repos",
                        ".env.example usage is moderate" if any(r["score"] > 80 for r in valid_repos) else "Missing .env.example in most repos"
                    ]
                },
                "code_hygiene": {
                    "score": round(cat_sums["hyg"] / count) if count > 0 else 0,
                    "max": 20,
                    "percentage": round((cat_sums["hyg"] / (count * 20)) * 100) if count > 0 else 0,
                    "details": [
                        "Linting configs found in multiple projects" if cat_sums["hyg"] > 50 else "Linting is generally neglected",
                        "Docker usage identified in some projects" if any("dockerfile" in r.get("name", "").lower() for r in valid_repos) else "No Dockerfiles detected"
                    ]
                }
            }

            sorted_repos = sorted(valid_repos, key=lambda x: x["score"], reverse=True)
            best = sorted_repos[0] if sorted_repos else None
            worst = sorted_repos[-1] if sorted_repos else None

            # Quick fixes
            fixes = []
            missing_license = sum(1 for r in valid_repos if not r["has_license"])
            missing_tests = sum(1 for r in valid_repos if not r["has_tests"])
            if missing_license > 0: fixes.append(f"Add LICENSE to {missing_license} repos")
            if missing_tests > 0: fixes.append(f"Add tests to {missing_tests} repos")
            if sum(1 for r in valid_repos if not r["has_cicd"]) > 0: fixes.append("Setup GitHub Actions for CI/CD")

            grade = "F"
            if avg_score >= 85: grade = "A+"
            elif avg_score >= 75: grade = "A"
            elif avg_score >= 65: grade = "B"
            elif avg_score >= 50: grade = "C"
            elif avg_score >= 30: grade = "D"

            comparison = "Average"
            if avg_score > 70: comparison = "Above Average 📈"
            elif avg_score < 40: comparison = "Below Average 📉"

            return {
                "overall_score": avg_score,
                "grade": grade,
                "total_repos_analyzed": count,
                "category_scores": category_scores,
                "best_repo": {
                    "name": best["name"],
                    "score": best["score"],
                    "reason": "Complete documentation and solid structure" if best["score"] > 80 else "Top performer in this set"
                } if best else None,
                "worst_repo": {
                    "name": worst["name"],
                    "score": worst["score"],
                    "reason": "Minimal documentation and missing key meta files"
                } if worst else None,
                "repo_scores": valid_repos,
                "quick_fixes": fixes,
                "industry_comparison": comparison
            }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Code Quality Error: {str(e)}")


@router.get("/{username}/growth")
async def get_growth(username: str):
    """
    Analyze developer growth over time.
    """
    from datetime import datetime, date
    from collections import defaultdict

    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github.v3+json"}
        if github_token:
            headers["Authorization"] = f"Bearer {github_token}"

        async with httpx.AsyncClient(timeout=30) as client:
            # 1. Fetch Profile
            prof_resp = await client.get(f"https://api.github.com/users/{username}", headers=headers)
            if prof_resp.status_code != 200:
                raise HTTPException(status_code=prof_resp.status_code, detail="User not found")
            profile = prof_resp.json()

            # 2. Fetch Repos (up to 100, sorted by created_at)
            repos_resp = await client.get(
                f"https://api.github.com/users/{username}/repos",
                headers=headers,
                params={"per_page": 100, "sort": "created", "direction": "asc"}
            )
            repos = repos_resp.json() if repos_resp.status_code == 200 else []

            # 3. Fetch Events (up to 100)
            events_resp = await client.get(
                f"https://api.github.com/users/{username}/events",
                headers=headers,
                params={"per_page": 100}
            )
            events = events_resp.json() if events_resp.status_code == 200 else []

        # Logic for Repos Over Time
        repos_by_month = defaultdict(int)
        cumulative_repos = []
        current_cumulative = 0
        
        # Sort and process repos
        sorted_repos = sorted(repos, key=lambda x: x["created_at"])
        for r in sorted_repos:
            dt = datetime.strptime(r["created_at"], "%Y-%m-%dT%H:%M:%SZ")
            month_key = dt.strftime("%b %Y")
            repos_by_month[month_key] += 1

        # We need a sorted list of months for the charts
        months = []
        if sorted_repos:
            start_date = datetime.strptime(sorted_repos[0]["created_at"], "%Y-%m-%dT%H:%M:%SZ")
            end_date = datetime.now()
            
            curr = start_date
            while curr <= end_date:
                m_key = curr.strftime("%b %Y")
                if m_key not in months:
                    months.append(m_key)
                # Next month
                if curr.month == 12:
                    curr = curr.replace(year=curr.year + 1, month=1)
                else:
                    curr = curr.replace(month=curr.month + 1)

        for m in months:
            count = repos_by_month.get(m, 0)
            current_cumulative += count
            cumulative_repos.append({"month": m, "count": count, "cumulative": current_cumulative})

        # Stars Growth (Estimate)
        # We don't have historical star data without extra API calls, so we'll distribute current stars across repo life
        stars_over_time = []
        current_cumulative_stars = 0
        stars_by_month = defaultdict(int)

        for r in repos:
            stars = r.get("stargazers_count", 0)
            if stars > 0:
                dt = datetime.strptime(r["created_at"], "%Y-%m-%dT%H:%M:%SZ")
                m_key = dt.strftime("%b %Y")
                stars_by_month[m_key] += stars

        for m in months:
            count = stars_by_month.get(m, 0)
            current_cumulative_stars += count
            stars_over_time.append({"month": m, "stars": count, "cumulative": current_cumulative_stars})

        # Followers Growth (Estimate)
        followers_current = profile.get("followers", 0)
        joined_date = datetime.strptime(profile["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        age_days = (datetime.now() - joined_date).days
        age_months = max(1, age_days // 30)
        avg_followers_per_month = followers_current / age_months

        followers_estimate = []
        cum_followers = 0
        for m in months:
            # We use a bit of randomness or just average to simulate growth
            cum_followers += avg_followers_per_month
            followers_estimate.append({"month": m, "followers": round(avg_followers_per_month, 1), "cumulative": round(cum_followers)})

        # Activity Over Time
        activity_by_month = defaultdict(int)
        for e in events:
            dt = datetime.strptime(e["created_at"], "%Y-%m-%dT%H:%M:%SZ")
            m_key = dt.strftime("%b %Y")
            activity_by_month[m_key] += 1
        
        # We only have recent activity (from events), so we fill the last 3-6 months
        activity_over_time = []
        for m in months[-6:]: # last 6 months
            activity_over_time.append({"month": m, "events": activity_by_month.get(m, 0)})

        # Milestones
        milestones = []
        if sorted_repos:
            milestones.append({
                "icon": "🎉",
                "title": "First Repository",
                "date": sorted_repos[0]["created_at"][:10],
                "description": f"Created first repo: {sorted_repos[0]['name']}"
            })
            if len(sorted_repos) >= 10:
                milestones.append({
                    "icon": "🚀",
                    "title": "10 Repositories",
                    "date": sorted_repos[9]["created_at"][:10],
                    "description": "Reached a decade of projects"
                })
        
        if followers_current >= 10:
             # Just pick a date in the middle for estimation if unknown
             milestones.append({
                 "icon": "👥",
                 "title": "Community Growth",
                 "date": months[len(months)//2] if months else "N/A",
                 "description": f"Reached {followers_current} followers milestone"
             })

        # Velocity & Trajectory
        velocity = "Slow"
        if age_months > 0:
            repos_per_month = len(repos) / age_months
            if repos_per_month > 1: velocity = "Fast"
            elif repos_per_month > 0.3: velocity = "Medium"

        trajectory = "Stable"
        if len(activity_over_time) >= 2:
            last = activity_over_time[-1]["events"]
            prev = activity_over_time[-2]["events"]
            if last > prev * 1.2: trajectory = "Rising"
            elif last < prev * 0.8: trajectory = "Declining"

        return {
            "account_age_days": age_days,
            "account_age_text": f"{age_days // 365} years { (age_days % 365) // 30 } months" if age_days > 365 else f"{age_days // 30} months",
            "joined_date": profile["created_at"][:10],
            "growth_velocity": velocity,
            "trajectory": trajectory,
            "repos_over_time": cumulative_repos,
            "stars_over_time": stars_over_time,
            "followers_estimate": followers_estimate,
            "activity_over_time": activity_over_time,
            "milestones": milestones,
            "peak_month": max(activity_by_month.items(), key=lambda x: x[1])[0] if activity_by_month else "N/A",
            "peak_activity": max(activity_by_month.values()) if activity_by_month else 0,
            "total_stars": sum(r.get("stargazers_count", 0) for r in repos),
            "avg_stars_per_repo": round(sum(r.get("stargazers_count", 0) for r in repos) / len(repos), 1) if repos else 0,
            "growth_summary": f"Consistent developer journey spanning {age_days // 30} months with {len(repos)} projects created."
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Growth Analysis Error: {str(e)}")


@router.get("/{username}/open-source")
async def get_open_source(username: str):
    """
    Map user's contributions to open source projects.
    """
    from collections import Counter, defaultdict

    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github+json"}
        if github_token:
            headers["Authorization"] = f"Bearer {github_token}"

        async with httpx.AsyncClient(timeout=30) as client:
            # 1. Fetch Events
            events_resp = await client.get(
                f"https://api.github.com/users/{username}/events",
                headers=headers,
                params={"per_page": 100}
            )
            events = events_resp.json() if events_resp.status_code == 200 else []

            # 2. Fetch User's Repos (to ensure we identify external ones)
            repos_resp = await client.get(
                f"https://api.github.com/users/{username}/repos",
                headers=headers,
                params={"per_page": 100}
            )
            user_repos = {r["name"].lower() for r in repos_resp.json()} if repos_resp.status_code == 200 else set()

            # 3. Fetch Starred Repos
            starred_resp = await client.get(
                f"https://api.github.com/users/{username}/starred",
                headers=headers,
                params={"per_page": 50}
            )
            starred = starred_resp.json() if starred_resp.status_code == 200 else []

        # Analyze Events for External Contributions
        external_repos = defaultdict(lambda: {
            "contribution_types": set(),
            "contribution_count": 0,
            "last_contribution": "",
            "repo_url": ""
        })
        
        type_counts = Counter()
        forks = []

        for e in events:
            repo_full_name = e["repo"]["name"]
            owner = repo_full_name.split("/")[0]
            
            # If not user's own repo
            if owner.lower() != username.lower():
                etype = e["type"]
                type_counts[etype] += 1
                
                if etype == "ForkEvent":
                    forks.append({
                        "repo": repo_full_name,
                        "stars": 0, # will update if in top 10
                        "language": "N/A"
                    })
                
                ext = external_repos[repo_full_name]
                ext["contribution_types"].add(etype)
                ext["contribution_count"] += 1
                if not ext["last_contribution"] or e["created_at"] > ext["last_contribution"]:
                    ext["last_contribution"] = e["created_at"]
                if not ext["repo_url"]:
                    ext["repo_url"] = f"https://github.com/{repo_full_name}"

        # Fetch extra info for top repos
        top_repo_names = sorted(external_repos.keys(), key=lambda r: external_repos[r]["contribution_count"], reverse=True)[:10]
        top_contributed_repos = []
        
        async with httpx.AsyncClient(timeout=15) as client:
            async def fetch_repo_info(fullname):
                try:
                    r = await client.get(f"https://api.github.com/repos/{fullname}", headers=headers)
                    if r.status_code == 200:
                        rj = r.json()
                        ext_info = external_repos[fullname]
                        return {
                            "repo": fullname,
                            "owner": fullname.split("/")[0],
                            "description": rj.get("description", ""),
                            "stars": rj.get("stargazers_count", 0),
                            "language": rj.get("language", "N/A"),
                            "contribution_count": ext_info["contribution_count"],
                            "contribution_types": list(ext_info["contribution_types"]),
                            "last_contribution": ext_info["last_contribution"][:10],
                            "repo_url": ext_info["repo_url"]
                        }
                except: pass
                return None

            top_infos = await asyncio.gather(*[fetch_repo_info(n) for n in top_repo_names])
            top_contributed_repos = [i for i in top_infos if i]

        # Aggregate Orgs and Languages
        orgs = {r["owner"] for r in top_contributed_repos}
        langs = {r["language"] for r in top_contributed_repos if r["language"] != "N/A"}
        
        total_ext_contribs = sum(type_counts.values())
        
        level = "Not Yet 🌱"
        if total_ext_contribs > 50: level = "Maintainer 🏆"
        elif total_ext_contribs > 20: level = "Core ⭐"
        elif total_ext_contribs > 5: level = "Active 🔥"
        elif total_ext_contribs > 0: level = "Casual 👋"

        # OS Score Calculation (0-100)
        os_score = min(100, (total_ext_contribs * 2) + (len(external_repos) * 5) + (len(orgs) * 10))

        return {
            "total_external_contributions": total_ext_contribs,
            "total_external_repos": len(external_repos),
            "is_open_source_contributor": total_ext_contribs > 0,
            "contributor_level": level,
            "contribution_types_summary": dict(type_counts),
            "top_contributed_repos": top_contributed_repos,
            "languages_contributed_to": list(langs),
            "organizations_contributed_to": list(orgs),
            "forked_repos": forks[:5],
            "starred_repos_sample": [
                {
                    "repo": s["full_name"],
                    "language": s.get("language", "N/A"),
                    "stars": s.get("stargazers_count", 0)
                } for s in starred[:5]
            ],
            "open_source_score": os_score,
            "impact_summary": f"{level.split(' ')[0]} contributor with focus on {list(langs)[0] if langs else 'diverse'} technologies." if total_ext_contribs > 0 else "Beginning the open source journey."
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Open Source Analysis Error: {str(e)}")


@router.get("/{username}/personality")
async def get_personality(username: str):
    """
    Generate an AI developer personality profile.
    """
    try:
        # 1. Fetch all data in parallel
        # Note: activity pattern and streak fetching might take time
        # but for personality we need a wide overview
        results = await asyncio.gather(
            github_service.get_full_data(username),
            github_service.get_user_languages(username),
            github_service.get_activity_pattern(username),
            get_open_source(username) # reuse to get OSS stats
        )
        
        full_data, languages, activity, oss = results
        profile = full_data["profile"]
        repos = full_data["repos"]

        # Local indicators for the context
        coding_time = activity.get("developer_type", "Unknown")
        top_lang = languages.get("top_language", "Unknown")
        
        fork_count = sum(1 for r in repos if r.get("fork"))
        repo_style = "Idea Explorer" if len(repos) > 30 else "Deep Diver"
        if fork_count > len(repos) / 2: repo_style = "Open Source Fan"

        # Social style
        followers = profile.get("followers", 0)
        following = profile.get("following", 0)
        social_style = "Team Player"
        if followers > 50 and followers > following * 2: social_style = "Community Leader"
        elif following > 50 and following > followers * 2: social_style = "Knowledge Seeker"
        elif followers < 5 and following < 5: social_style = "Silent Coder"

        # AI prompt construction
        personality_context = {
            "coding_time": coding_time,
            "top_language": top_lang,
            "repo_style": repo_style,
            "social_style": social_style,
            "oss_impact": oss.get("impact_summary")
        }

        system_prompt = (
            "You are a developer psychologist. Analyze this GitHub profile data "
            "and determine their developer personality type.\n\n"
            f"Profile: {json.dumps(profile)}\n"
            f"Top Languages: {json.dumps(languages['languages'][:5])}\n"
            f"Activity: {json.dumps(activity)}\n"
            f"Growth/OSS Markers: {json.dumps(personality_context)}\n\n"
            "Return ONLY this exact JSON format:\n"
            "{\n"
            '  "personality_type": "The Architect|The Explorer|The Craftsman|The Sage|The Guardian|The Innovator|The Connector|The Ninja",\n'
            '  "personality_emoji": "🏗️|🗺️|⚒️|🧙|🛡️|💡|🤝|🥷",\n'
            '  "tagline": "One catchy line describing this developer",\n'
            '  "description": "2-3 sentences describing personality in detail",\n'
            '  "strengths": ["strength1", "strength2", "strength3", "strength4"],\n'
            '  "weaknesses": ["weakness1", "weakness2", "weakness3"],\n'
            '  "work_style": "How this developer likes to work",\n'
            '  "ideal_role": "Best job title for this developer",\n'
            '  "ideal_team": "What kind of team suits them",\n'
            '  "famous_developer_match": "Name string",\n'
            '  "famous_match_reason": "Why they match",\n'
            '  "coding_superpower": "Unique superpower",\n'
            '  "kryptonite": "Their biggest weakness",\n'
            '  "fun_fact": "One observation",\n'
            '  "compatibility": {\n'
            '    "The Architect": 85,\n'
            '    "The Explorer": 60,\n'
            '    "The Craftsman": 90,\n'
            '    "The Sage": 45,\n'
            '    "The Guardian": 70,\n'
            '    "The Innovator": 55,\n'
            '    "The Connector": 40,\n'
            '    "The Ninja": 75\n'
            '  },\n'
            '  "traits": {\n'
            '    "creativity": 0-100,\n'
            '    "consistency": 0-100,\n'
            '    "collaboration": 0-100,\n'
            '    "innovation": 0-100,\n'
            '    "attention_to_detail": 0-100,\n'
            '    "speed": 0-100\n'
            '  }\n'
            "}"
        )

        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Analyze profile for {username}"},
            ],
            max_tokens=2000,
            temperature=0.4,
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        
        personality = json.loads(raw)
        return personality

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Personality Error: {str(e)}")


@router.get("/{username}/achievements")
async def get_achievements(username: str):
    """
    Check and return developer achievement badges.
    """
    from datetime import datetime
    try:
        results = await asyncio.gather(
            github_service.get_full_data(username),
            github_service.get_contributions(username),
            github_service.get_user_languages(username),
        )
        
        full_data, contributions, languages = results
        profile = full_data["profile"]
        repos = full_data["repos"]
        
        # Base stats
        total_stars = sum(r.get("stargazers_count", 0) for r in repos)
        total_forks = sum(r.get("forks_count", 0) for r in repos)
        public_repos = profile.get("public_repos", 0)
        followers = profile.get("followers", 0)
        following = profile.get("following", 0)
        
        created_at = datetime.strptime(profile["created_at"], "%Y-%m-%dT%H:%M:%SZ")
        age_years = (datetime.now() - created_at).days / 365.25
        
        yearly_contribs = contributions.get("totalContributions", 0)
        
        # Repo checks
        repos_with_readme = sum(1 for r in repos if r.get("description") or r.get("has_pages")) # Close enough
        repos_with_license = sum(1 for r in repos if r.get("license"))
        
        # Specific badge definitions
        achievements = [
            # LEGENDARY
            {"id": "stars_10k", "cat": "LEGENDARY", "name": "🏆 10K Stars Club", "desc": "Earned 10,000+ stars", "val": total_stars, "target": 10000, "unit": "stars", "color": "#FFD700"},
            {"id": "os_legend", "cat": "LEGENDARY", "name": "👑 Open Source Legend", "desc": "10,000+ followers", "val": followers, "target": 10000, "unit": "followers", "color": "#FFD700"},
            {"id": "prolific", "cat": "LEGENDARY", "name": "🌟 Prolific Creator", "desc": "100+ public repositories", "val": public_repos, "target": 100, "unit": "repos", "color": "#FFD700"},
            {"id": "warrior", "cat": "LEGENDARY", "name": "🔥 Commit Warrior", "desc": "1,000+ contributions this year", "val": yearly_contribs, "target": 1000, "unit": "commits", "color": "#FFD700"},
            {"id": "decade", "cat": "LEGENDARY", "name": "💎 Diamond Coder", "desc": "10+ years on GitHub", "val": round(age_years, 1), "target": 10, "unit": "years", "color": "#FFD700"},
            
            # EPIC
            {"id": "stars_1k", "cat": "EPIC", "name": "⭐ Star Collector", "desc": "1,000+ stars", "val": total_stars, "target": 1000, "unit": "stars", "color": "#A855F7"},
            {"id": "rocket", "cat": "EPIC", "name": "🚀 Repo Rocket", "desc": "50+ repositories", "val": public_repos, "target": 50, "unit": "repos", "color": "#A855F7"},
            {"id": "builder", "cat": "EPIC", "name": "👥 Community Builder", "desc": "1,000+ followers", "val": followers, "target": 1000, "unit": "followers", "color": "#A855F7"},
            {"id": "fork_master", "cat": "EPIC", "name": "🔄 Fork Master", "desc": "500+ forks gained", "val": total_forks, "target": 500, "unit": "forks", "color": "#A855F7"},
            
            # RARE
            {"id": "polyglot", "cat": "RARE", "name": "🌍 Polyglot", "desc": "Uses 5+ different languages", "val": len(languages["languages"]), "target": 5, "unit": "languages", "color": "#3B82F6"},
            {"id": "license", "cat": "RARE", "name": "🛡️ License Keeper", "desc": "Has LICENSE in 70%+ repos", "val": repos_with_license, "target": int(len(repos)*0.7) or 1, "unit": "licensed repos", "color": "#3B82F6"},
            {"id": "adopter", "cat": "RARE", "name": "🌱 Early Adopter", "desc": "5+ years on GitHub", "val": round(age_years, 1), "target": 5, "unit": "years", "color": "#3B82F6"},
            
            # COMMON
            {"id": "first_repo", "cat": "COMMON", "name": "🎉 First Repo", "desc": "Created your first repo", "val": len(repos), "target": 1, "unit": "repo", "color": "#22C55E"},
            {"id": "first_star", "cat": "COMMON", "name": "⭐ First Star", "desc": "Received your first star", "val": total_stars, "target": 1, "unit": "star", "color": "#22C55E"},
            {"id": "complete", "cat": "COMMON", "name": "👤 Profile Complete", "desc": "Bio, location, and website set", "val": sum(1 for k in ["bio", "location", "blog"] if profile.get(k)) , "target": 3, "unit": "fields", "color": "#22C55E"},
            {"id": "package", "cat": "COMMON", "name": "📦 Package Publisher", "desc": "Shared package definitions", "val": sum(1 for r in repos if any(f.name in ["package.json", "requirements.txt"] for f in [])) , "target": 1, "unit": "repo", "color": "#22C55E"}, # Placeholder for logic
            
            # FUN
            {"id": "pakistan", "cat": "FUN", "name": "🇵🇰 Made in Pakistan", "desc": "Representing Pakistan!", "val": 1 if "Pakistan" in (profile.get("location") or "") else 0, "target": 1, "unit": "location", "color": "#EC4899"},
            {"id": "ai", "cat": "FUN", "name": "🤖 AI Explorer", "desc": "Projects involving AI/ML", "val": sum(1 for r in repos if any(x in r["name"].lower() for x in ["ai", "ml", "gpt", "llm"])), "target": 1, "unit": "repo", "color": "#EC4899"},
            {"id": "web", "cat": "FUN", "name": "🌐 Web Wizard", "desc": "5+ repos with Web stack", "val": sum(1 for r in repos if r.get("language") in ["HTML", "CSS", "JavaScript", "TypeScript"]), "target": 5, "unit": "repos", "color": "#EC4899"},
            {"id": "lucky", "cat": "FUN", "name": "🔢 Lucky Number", "desc": "Total repos is 7, 13, or 42", "val": 1 if public_repos in [7, 13, 42] else 0, "target": 1, "unit": "luck", "color": "#EC4899"},
        ]

        earned_badges = []
        unearned_badges = []
        
        for a in achievements:
            earned = a["val"] >= a["target"]
            badge_obj = {
                "id": a["id"],
                "name": a["name"],
                "description": a["desc"],
                "category": a["cat"],
                "earned": earned,
                "progress": min(100, int((a["val"] / a["target"]) * 100)) if a["target"] > 0 else 100,
                "progress_text": f"{a['val']} / {a['target']} {a['unit']}",
                "color": a["color"],
                "unlock_hint": None if earned else f"Need {a['target'] - a['val']} more {a['unit']} to unlock"
            }
            if earned: earned_badges.append(badge_obj)
            else: unearned_badges.append(badge_obj)

        earned_count = len(earned_badges)
        title = "Newcomer 🌱"
        if earned_count > 25: title = "Open Source Legend 👑"
        elif earned_count > 20: title = "GitHub Master ⭐"
        elif earned_count > 15: title = "Expert Developer 🔥"
        elif earned_count > 10: title = "Skilled Coder ⚡"
        elif earned_count > 5: title = "Rising Developer 📈"

        badges_by_cat = {}
        for b in earned_badges + unearned_badges:
            if b["category"] not in badges_by_cat: badges_by_cat[b["category"]] = []
            badges_by_cat[b["category"]].append(b)

        return {
            "total_badges": len(achievements),
            "earned_count": earned_count,
            "completion_percentage": int((earned_count / len(achievements)) * 100) if achievements else 0,
            "rarest_badge": earned_badges[0]["name"] if earned_badges else "None",
            "badges_by_category": badges_by_cat,
            "badge_score": earned_count * 100,
            "title": title
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Achievements Error: {str(e)}")


@router.get("/{username}/resume")
async def get_resume(username: str):
    """
    Generate a professional AI resume from GitHub data.
    """
    try:
        # Fetch profile and languages
        results = await asyncio.gather(
            github_service.get_full_data(username),
            github_service.get_user_languages(username),
        )
        
        full_data, languages_data = results
        profile = full_data["profile"]
        repos = full_data["repos"]
        
        # Get score
        score_data = score_service.calculate_score(profile, repos)

        # AI prompt construction 
        # Cap repos to avoid context window issues
        repos_summary = [
            {
                "name": r["name"],
                "description": r.get("description", ""),
                "stars": r.get("stargazers_count", 0),
                "language": r.get("language", ""),
                "url": r.get("html_url", "")
            }
            for r in repos if not r.get("fork")
        ][:15]

        system_prompt = (
            "You are a professional resume writer and tech recruiter. "
            "Generate a high-impact professional resume in strict JSON format.\n\n"
            f"Profile: {json.dumps(profile)}\n"
            f"Top Languages: {json.dumps(languages_data.get('languages', [])[:5])}\n"
            f"Recent Repos: {json.dumps(repos_summary)}\n"
            f"Dev Score Context: {json.dumps(score_data)}\n\n"
            "Return ONLY this exact JSON structure:\n"
            "{\n"
            '  "summary": "Professional summary paragraph",\n'
            '  "skills": {\n'
            '    "languages": ["lang1", "lang2"],\n'
            '    "frameworks": ["frame1", "frame2"],\n'
            '    "tools": ["tool1", "tool2"],\n'
            '    "databases": ["db1", "db2"],\n'
            '    "cloud": ["cloud1", "cloud2"]\n'
            '  },\n'
            '  "experience_level": "Junior|Mid|Senior",\n'
            '  "years_estimated": number,\n'
            '  "projects": [\n'
            '    {\n'
            '      "name": "Project Name",\n'
            '      "description": "Short description",\n'
            '      "technologies": ["tech1", "tech2"],\n'
            '      "github_url": "url",\n'
            '      "highlights": ["achievement1", "achievement2"]\n'
            '    }\n'
            '  ],\n'
            '  "education_placeholder": "Degree Name",\n'
            '  "certifications_placeholder": "Cert Name",\n'
            '  "soft_skills": ["skill1", "skill2"],\n'
            '  "resume_title": "Role Title",\n'
            '  "keywords": ["tag1", "tag2"]\n'
            "}"
        )

        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create resume for {username}"},
            ],
            max_tokens=2500,
            temperature=0.2, # Lower temperature for structural consistency
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        
        resume_json = json.loads(raw)
        
        return {
            "resume": resume_json,
            "profile": profile
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Resume Generation Error: {str(e)}")


@router.get("/{username}/readme-generator")
async def get_readme_generator(username: str):
    """
    Generate an impressive GitHub profile README using data-driven insights.
    """
    try:
        # Fetch data concurrently
        results = await asyncio.gather(
            github_service.get_full_data(username),
            github_service.get_user_languages(username),
        )
        
        full_data, languages_data = results
        profile = full_data["profile"]
        repos = full_data["repos"]
        score_data = score_service.calculate_score(profile, repos)

        # Simplify repos for AI context
        repos_summary = [
            {
                "name": r["name"],
                "description": r.get("description", ""),
                "stars": r.get("stargazers_count", 0),
                "language": r.get("language", ""),
                "topics": r.get("topics", [])
            }
            for r in repos if not r.get("fork")
        ][:10]

        system_prompt = (
            "You are a GitHub profile README expert. Create a complete, incredible README.md for this developer.\n\n"
            f"Profile: {json.dumps(profile)}\n"
            f"Top Repos: {json.dumps(repos_summary)}\n"
            f"Languages: {json.dumps(languages_data.get('languages', [])[:5])}\n"
            f"Score Context: {json.dumps(score_data)}\n\n"
            "Return ONLY this exact JSON format:\n"
            "{\n"
            '  "readme_content": "Full markdown content with sections (Header, About, Skills with badges, Stats widgets, Projects, Contact, Snake animation placeholder)",\n'
            '  "sections_used": ["header", "about", "skills", "stats", "projects", "contact"],\n'
            '  "badges": [\n'
                '    { "name": "Python", "url": "https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" }\n'
            '  ],\n'
            '  "typing_effect_texts": ["Full Stack Developer", "Open Source Enthusiast"],\n'
            '  "color_scheme": "radical",\n'
            '  "fun_facts": ["fact1", "fact2"]\n'
            "}"
        )

        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Generate amazing README for {username}"},
            ],
            max_tokens=3000,
            temperature=0.4,
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        
        readme_data = json.loads(raw)
        return readme_data

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{username}/repo-health")
async def get_repo_health(username: str):
    """
    Perform a comprehensive health check on user's repositories.
    """
    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Authorization": f"token {github_token}"} if github_token else {}
        
        # 1. Fetch repos (last 20 to avoid rate limits)
        repos_url = f"https://api.github.com/users/{username}/repos?per_page=20&sort=updated"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(repos_url, headers=headers)
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail="Failed to fetch repos")
            repos = resp.json()

        async def check_files(repo_name):
            # Check for high-signal files
            files_to_check = [
                "README.md", "README", "LICENSE", ".gitignore",
                "tests", "__tests__", ".github/workflows",
                ".eslintrc", ".pylintrc", "prettier.config.js", ".prettierrc",
                "CONTRIBUTING.md", "CHANGELOG.md", ".env.example"
            ]
            
            # Use trees API if possible for speed, but for simplicity let's use contents checks
            # Caching contents for 50 repos is heavy, so we gather checks
            url = f"https://api.github.com/repos/{username}/{repo_name}/contents/"
            try:
                r = await client.get(url, headers=headers)
                if r.status_code != 200: return []
                return [f["path"] for f in r.json()]
            except:
                return []

        async with httpx.AsyncClient(timeout=20.0) as client:
            repo_file_lists = await asyncio.gather(*[check_files(r["name"]) for r in repos])

        analyzed_repos = []
        for i, repo in enumerate(repos):
            files = repo_file_lists[i]
            score = 0
            checks = {
                "has_readme": any("README" in f.upper() for f in files),
                "has_license": any("LICENSE" in f.upper() for f in files),
                "has_gitignore": ".gitignore" in files,
                "has_description": bool(repo.get("description")),
                "has_tests": any("tests" in f.lower() for f in files),
                "has_cicd": any(".github/workflows" in f or "workflows" in f for f in files),
                "has_linter": any(l in "".join(files) for l in [".eslintrc", ".pylintrc", "prettier", "black", "ruff"]),
                "has_contributing": any("CONTRIBUTING" in f.upper() for f in files),
                "has_changelog": any("CHANGELOG" in f.upper() for f in files),
                "has_env_example": any(".env.example" in f for f in files),
                "recently_updated": (datetime.now() - datetime.strptime(repo["updated_at"], "%Y-%m-%dT%H:%M:%SZ")).days < 30,
                "has_topics": len(repo.get("topics", [])) > 0
            }

            # Scoring
            if checks["has_readme"]: score += 15
            if checks["has_license"]: score += 10
            if checks["has_gitignore"]: score += 10
            if checks["has_description"]: score += 5
            
            if checks["has_tests"]: score += 10
            if checks["has_cicd"]: score += 10
            if checks["has_linter"]: score += 10
            
            if checks["has_contributing"]: score += 8
            if checks["has_changelog"]: score += 6
            if checks["has_env_example"]: score += 6
            
            if checks["recently_updated"]: score += 5
            if checks["has_topics"]: score += 5

            # Quick Fixes
            quick_fixes = []
            if not checks["has_license"]:
                quick_fixes.append({"issue": "Missing LICENSE", "fix": "Add a LICENSE file (MIT/Apache recommended)", "impact": "+10 pts", "priority": "high"})
            if not checks["has_readme"]:
                quick_fixes.append({"issue": "No README", "fix": "Create a README.md with project overview", "impact": "+15 pts", "priority": "critical"})
            if not checks["has_tests"]:
                quick_fixes.append({"issue": "No tests", "fix": "Add a tests/ directory to verify code", "impact": "+10 pts", "priority": "medium"})

            # Grade & Status
            grade = "F"
            status = "Critical"
            if score >= 90: grade, status = "A+", "Healthy"
            elif score >= 80: grade, status = "A", "Healthy"
            elif score >= 70: grade, status = "B", "Good"
            elif score >= 50: grade, status = "C", "Fair"
            elif score >= 30: grade, status = "D", "Needs Work"

            analyzed_repos.append({
                "name": repo["name"],
                "health_score": min(score, 100),
                "grade": grade,
                "status": status,
                "checks": checks,
                "missing": [k.replace("has_", "") for k, v in checks.items() if not v],
                "quick_fixes": quick_fixes[:2],
                "stars": repo.get("stargazers_count", 0),
                "forks": repo.get("forks_count", 0),
                "language": repo.get("language", "Unknown"),
                "url": repo["html_url"],
                "updated_at": repo["updated_at"]
            })

        analyzed_repos.sort(key=lambda x: x["health_score"], reverse=True)
        
        avg_health = int(sum(r["health_score"] for r in analyzed_repos) / len(analyzed_repos)) if analyzed_repos else 0
        overall_grade = "C"
        if avg_health >= 85: overall_grade = "A"
        elif avg_health >= 70: overall_grade = "B"
        
        return {
            "total_repos": len(repos),
            "analyzed_repos": len(analyzed_repos),
            "average_health": avg_health,
            "overall_grade": overall_grade,
            "healthy_count": len([r for r in analyzed_repos if r["status"] == "Healthy"]),
            "fair_count": len([r for r in analyzed_repos if r["status"] == "Fair" or r["status"] == "Good"]),
            "critical_count": len([r for r in analyzed_repos if r["status"] == "Critical" or r["status"] == "Needs Work"]),
            "repos": analyzed_repos,
            "top_repo": analyzed_repos[0] if analyzed_repos else None,
            "worst_repo": analyzed_repos[-1] if analyzed_repos else None,
            "improvement_plan": [
                f"Add LICENSE files to {len([r for r in analyzed_repos if not r['checks']['has_license']])} repos.",
                "Implement tests in 5 most important repos.",
                f"Update descriptions for {len([r for r in analyzed_repos if not r['checks']['has_description']])} empty repos."
            ],
            "estimated_score": min(avg_health + 20, 100)
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Health Checker Error: {str(e)}")





@router.get("/{username}/commit-analysis")
async def get_commit_analysis(username: str):
    """
    Fetch commit messages across all repos, compute stats, and run AI quality analysis.
    """
    from collections import Counter

    try:
        github_token = os.getenv("GITHUB_TOKEN", "")
        headers = {"Accept": "application/vnd.github+json"}
        if github_token:
            headers["Authorization"] = f"Bearer {github_token}"

        async with httpx.AsyncClient(timeout=30) as client:
            # 1. Fetch repos
            repos_resp = await client.get(
                f"https://api.github.com/users/{username}/repos",
                headers=headers,
                params={"per_page": 30, "sort": "updated"}
            )
            if repos_resp.status_code == 404:
                raise HTTPException(status_code=404, detail="GitHub user not found")
            if repos_resp.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to fetch repositories")
            repos = repos_resp.json()

            # 2. Fetch commits for all repos simultaneously
            async def fetch_commits(repo_name: str):
                try:
                    r = await client.get(
                        f"https://api.github.com/repos/{username}/{repo_name}/commits",
                        headers=headers,
                        params={"author": username, "per_page": 20}
                    )
                    return r.json() if r.status_code == 200 else []
                except Exception:
                    return []

            all_commit_lists = await asyncio.gather(
                *[fetch_commits(repo["name"]) for repo in repos if not repo.get("fork")]
            )

        # 3. Collect messages (cap at 200)
        messages = []
        for commit_list in all_commit_lists:
            if not isinstance(commit_list, list):
                continue
            for c in commit_list:
                try:
                    msg = c["commit"]["message"].split("\n")[0].strip()
                    if msg:
                        messages.append(msg)
                except (KeyError, TypeError):
                    continue

        messages = messages[:200]

        if not messages:
            raise HTTPException(status_code=422, detail="No commit messages found for this user.")

        # 4. Local stats (no AI)
        STOP_WORDS = {"the", "a", "an", "fix", "add", "update", "and", "to", "for", "in", "of", "on", "with", "is"}
        CONVENTIONAL_PREFIXES = ("feat:", "fix:", "docs:", "chore:", "refactor:", "test:", "style:", "perf:", "ci:", "build:")
        EMOJI_RE = re.compile(
            "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0\U000024C2-\U0001F251]+", flags=re.UNICODE
        )

        total = len(messages)
        avg_len = round(sum(len(m) for m in messages) / total, 1)
        short_msgs = [m for m in messages if len(m) < 10]
        conventional = [m for m in messages if m.lower().startswith(CONVENTIONAL_PREFIXES)]
        emoji_msgs = [m for m in messages if EMOJI_RE.match(m)]

        word_counter: Counter = Counter()
        for m in messages:
            for w in re.sub(r"[^a-zA-Z\s]", "", m).lower().split():
                if w not in STOP_WORDS and len(w) > 2:
                    word_counter[w] += 1

        most_used_words = [{"word": w, "count": c} for w, c in word_counter.most_common(10)]

        stats = {
            "total_commits_analyzed": total,
            "avg_message_length": avg_len,
            "short_messages": {
                "count": len(short_msgs),
                "examples": short_msgs[:5]
            },
            "conventional_commits": {
                "count": len(conventional),
                "percentage": round(len(conventional) / total * 100, 1)
            },
            "emoji_commits": {"count": len(emoji_msgs)},
            "most_used_words": most_used_words,
        }

        # 5. Groq AI analysis
        sample = messages[:80]  # keep prompt manageable
        messages_json = json.dumps(sample, indent=2)

        system_prompt = (
            f"You are a Git expert. Analyze these {len(sample)} commit messages from a developer "
            "and evaluate their commit message quality.\n\n"
            f"Commit messages:\n{messages_json}\n\n"
            "Return ONLY this exact JSON:\n"
            "{\n"
            '  "overall_score": 0-100,\n'
            '  "grade": "A+|A|B|C|D|F",\n'
            '  "descriptiveness_score": 0-100,\n'
            '  "consistency_score": 0-100,\n'
            '  "professionalism_score": 0-100,\n'
            '  "best_commits": ["top 3 best commit messages"],\n'
            '  "worst_commits": ["top 3 worst commit messages"],\n'
            '  "patterns": ["pattern1 observed", "pattern2 observed"],\n'
            '  "improvements": ["specific tip 1", "specific tip 2", "specific tip 3"],\n'
            '  "developer_style": "Descriptive Writer|Minimalist|Conventional Committer|Chaotic|Emoji Lover",\n'
            '  "style_description": "One sentence describing their commit style",\n'
            '  "example_rewrites": [\n'
            '    {\n'
            '      "original": "fix bug",\n'
            '      "improved": "fix: resolve null pointer in user authentication flow",\n'
            '      "reason": "why this is better"\n'
            '    }\n'
            '  ]\n'
            "}"
        )

        groq_client = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
        response = await groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Analyze the commit messages and return the JSON."},
            ],
            max_tokens=1800,
            temperature=0.3,
        )

        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        ai = json.loads(raw)

        return {**stats, **ai}

    except HTTPException:
        raise
    except json.JSONDecodeError as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"AI returned invalid JSON: {str(e)}")
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Commit Analysis Error: {str(e)}")



@router.get("/{username}")
async def analyze_user(username: str):
    try:
        data = await github_service.get_full_data(username)
        return data
    except HTTPException:
        raise
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"GitHub Error: {str(e)}")

@router.get("/{username}/summary")
async def get_summary(username: str):
    try:
        # Get profile + repos
        data = await github_service.get_full_data(username)
        profile = data["profile"]
        repos = data["repos"]
        
        # Call Groq AI
        summary = await ai_service.generate_summary(profile, repos)
        return {"summary": summary}
    except HTTPException:
        raise
    except Exception as e:
        print(f"Summary error for {username}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{username}/contributions")
async def get_user_contributions(username: str):
    try:
        contributions = await github_service.get_contributions(username)
        return contributions
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Contribution Error: {str(e)}")


@router.get("/{username}/score")
async def get_user_score(username: str):
    """
    Calculate and return the developer score.
    """
    try:
        data = await github_service.get_full_data(username)
        score = score_service.calculate_score(data.get("profile"), data.get("repos"))
        return score
    except HTTPException:
        raise
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Score Error: {str(e)}")


@router.get("/{username}/languages")
async def get_user_languages(username: str):
    try:
        result = await github_service.get_user_languages(username)
        return result
    except HTTPException:
        raise
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Languages Error: {str(e)}")

@router.get("/{username}/streak")
async def get_user_streak(username: str):
    try:
        result = await github_service.get_streak(username)
        return result
    except HTTPException:
        raise
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Streak Error: {str(e)}")

@router.get("/{username}/activity-pattern")
async def get_user_activity_pattern(username: str):
    try:
        result = await github_service.get_activity_pattern(username)
        return result
    except HTTPException:
        raise
    except Exception as e:
        if "User not found" in str(e):
            raise HTTPException(status_code=404, detail="GitHub user not found")
        print(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Activity Pattern Error: {str(e)}")




