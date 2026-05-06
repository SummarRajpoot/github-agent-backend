import httpx
import os
import asyncio
from typing import Dict, List, Any
from dotenv import load_dotenv
from fastapi import HTTPException

# Ensure environment variables are loaded if this module is imported early
load_dotenv()

GITHUB_API_URL = "https://api.github.com"
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

def get_headers():
    h = {
        "Accept": "application/vnd.github.v3+json"
    }
    token = os.getenv("GITHUB_TOKEN")
    if token and token.strip() and token != "your_github_token_here":
        h["Authorization"] = f"Bearer {token}"
    return h

async def get_user_profile(username: str):
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"https://api.github.com/users/{username}",
                headers=get_headers(),
                timeout=30.0
            )
            if response.status_code == 404:
                raise HTTPException(status_code=404, detail="User not found")
            if response.status_code == 401:
                raise HTTPException(status_code=401, detail="Invalid GitHub token")
            if response.status_code == 403:
                raise HTTPException(status_code=403, detail="Rate limit hit or forbidden")
            if response.status_code != 200:
                raise HTTPException(status_code=500, detail=f"GitHub API error: {response.status_code}")
            return response.json()
    except httpx.TimeoutException:
        raise HTTPException(status_code=408, detail="GitHub API request timed out")
    except httpx.HTTPError as e:
        raise HTTPException(status_code=500, detail=f"HTTP connectivity issue: {str(e)}")
    except HTTPException:
        raise
    except Exception as e:
        print(f"Profile error for {username}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

async def get_user_repos(username: str, per_page: int = 50) -> List[Dict[str, Any]]:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                f"{GITHUB_API_URL}/users/{username}/repos", 
                headers=get_headers(),
                params={"sort": "updated", "per_page": per_page}
            )
            if response.status_code == 404:
                raise HTTPException(status_code=404, detail="User or repositories not found")
            if response.status_code == 401:
                raise HTTPException(status_code=401, detail="Invalid GitHub token")
            if response.status_code == 403:
                raise HTTPException(status_code=403, detail="Rate limit hit or forbidden")
            if response.status_code != 200:
                raise HTTPException(status_code=500, detail=f"GitHub API error: {response.status_code}")
            return response.json()
    except httpx.TimeoutException:
        return []
    except Exception as e:
        print(f"Repos error for {username}: {str(e)}")
        return []

async def get_full_data(username: str) -> Dict[str, Any]:
    try:
        profile, repos = await asyncio.gather(
            get_user_profile(username),
            get_user_repos(username)
        )
        return {
            "profile": profile,
            "repos": repos
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error fetching full data for {username}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch user data: {str(e)}")

async def get_contributions(username: str):
    try:
        token = os.getenv("GITHUB_TOKEN")
        query = """
        query($username: String!) {
          user(login: $username) {
            contributionsCollection {
              contributionCalendar {
                totalContributions
                weeks {
                  contributionDays {
                    contributionCount
                    date
                    color
                  }
                }
              }
            }
          }
        }
        """
        async with httpx.AsyncClient(timeout=30.0) as client:
            headers = get_headers()
            if "Authorization" not in headers:
                return {"error": "Missing token for GraphQL"}
            
            response = await client.post(
                "https://api.github.com/graphql",
                json={"query": query, "variables": {"username": username}},
                headers=headers
            )
            if response.status_code != 200:
                return {"error": "GraphQL API failed"}
            
            data = response.json()
            if "errors" in data:
                return {"error": data["errors"][0]["message"]}
            
            calendar = data["data"]["user"]["contributionsCollection"]["contributionCalendar"]
            all_days = []
            for week in calendar["weeks"]:
                all_days.extend(week["contributionDays"])
            
            return {
                "total": calendar["totalContributions"],
                "weeks": calendar["weeks"],
                "days": all_days
            }
    except Exception as e:
        print(f"Contributions error: {str(e)}")
        return {"total": 0, "days": []}

async def get_orgs(username: str):
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(f"https://api.github.com/users/{username}/orgs", headers=get_headers())
            return resp.json() if resp.status_code == 200 else []
    except Exception:
        return []

async def get_followers_following(username: str):
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            f1, f2 = await asyncio.gather(
                client.get(f"https://api.github.com/users/{username}/followers?per_page=1", headers=get_headers()),
                client.get(f"https://api.github.com/users/{username}/following?per_page=1", headers=get_headers())
            )
            return {"followers": f1.json(), "following": f2.json()}
    except Exception:
        return {"followers": [], "following": []}

async def get_streak(username: str):
    try:
        contributions = await get_contributions(username)
        weeks = contributions.get("weeks", [])
        
        all_days = []
        for week in weeks:
            for day in week.get("contributionDays", []):
                all_days.append(day)
        
        all_days.sort(key=lambda x: x["date"])
        
        # Calculate current streak
        current_streak = 0
        for day in reversed(all_days):
            if day["contributionCount"] > 0:
                current_streak += 1
            else:
                break
        
        # Calculate longest streak
        longest_streak = 0
        temp_streak = 0
        longest_start = ""
        longest_end = ""
        temp_start = ""
        
        for day in all_days:
            if day["contributionCount"] > 0:
                if temp_streak == 0:
                    temp_start = day["date"]
                temp_streak += 1
                if temp_streak > longest_streak:
                    longest_streak = temp_streak
                    longest_start = temp_start
                    longest_end = day["date"]
            else:
                temp_streak = 0
        
        total = contributions.get("total", 0)
        
        last_contributed = ""
        for day in reversed(all_days):
            if day["contributionCount"] > 0:
                last_contributed = day["date"]
                break
        
        return {
            "current_streak": current_streak,
            "longest_streak": longest_streak,
            "total_this_year": total,
            "streak_status": "active" if current_streak > 0 else "broken",
            "last_contributed": last_contributed,
            "current_streak_start": all_days[-current_streak]["date"] if current_streak > 0 and all_days else "",
            "longest_streak_start": longest_start,
            "longest_streak_end": longest_end
        }
    except Exception as e:
        print(f"Streak error for {username}: {str(e)}")
        return {
            "current_streak": 0,
            "longest_streak": 0,
            "total_this_year": 0,
            "streak_status": "broken",
            "last_contributed": "",
            "current_streak_start": "",
            "longest_streak_start": "",
            "longest_streak_end": ""
        }

async def get_activity_pattern(username: str):
    try:
        token = os.getenv("GITHUB_TOKEN")
        async with httpx.AsyncClient() as client:
            events_r = await client.get(
                f"https://api.github.com/users/{username}/events",
                params={"per_page": 100},
                headers={"Authorization": f"Bearer {token}"},
                timeout=20.0
            )
            
            if events_r.status_code != 200:
                raise HTTPException(status_code=500, detail="Events fetch failed")
            
            events = events_r.json()
        
        days = {"Monday":0,"Tuesday":0,"Wednesday":0,"Thursday":0,"Friday":0,"Saturday":0,"Sunday":0}
        hours = {str(i): 0 for i in range(24)}
        months = {"Jan":0,"Feb":0,"Mar":0,"Apr":0,"May":0,"Jun":0,"Jul":0,"Aug":0,"Sep":0,"Oct":0,"Nov":0,"Dec":0}
        month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        day_names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        
        total_commits = 0
        
        for event in events:
            created_at = event.get("created_at", "")
            if not created_at:
                continue
            try:
                from datetime import datetime
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                day_name = day_names[dt.weekday()]
                days[day_name] += 1
                hours[str(dt.hour)] += 1
                month_name = month_names[dt.month - 1]
                months[month_name] += 1
                total_commits += 1
            except:
                continue
        
        most_active_day = max(days, key=days.get) if any(days.values()) else "Monday"
        most_active_hour = max(hours, key=hours.get) if any(hours.values()) else "12"
        most_active_month = max(months, key=months.get) if any(months.values()) else "Jan"
        
        hour_int = int(most_active_hour)
        if 5 <= hour_int < 9:
            dev_type = "Early Bird"
            dev_emoji = "🐦"
        elif 9 <= hour_int < 17:
            dev_type = "Work Hours"
            dev_emoji = "💼"
        elif 17 <= hour_int < 21:
            dev_type = "Evening Coder"
            dev_emoji = "🌆"
        else:
            dev_type = "Night Owl"
            dev_emoji = "🦉"
        
        return {
            "days": days,
            "hours": hours,
            "months": months,
            "most_active_day": most_active_day,
            "most_active_hour": int(most_active_hour),
            "most_active_month": most_active_month,
            "developer_type": dev_type,
            "developer_type_emoji": dev_emoji,
            "total_commits_analyzed": total_commits
        }
    except Exception as e:
        print(f"Activity pattern error for {username}: {str(e)}")
        return {
            "days": {},
            "hours": {},
            "months": {},
            "most_active_day": "Unknown",
            "most_active_hour": 12,
            "most_active_month": "Unknown",
            "developer_type": "Unknown",
            "developer_type_emoji": "💻",
            "total_commits_analyzed": 0
        }

async def get_user_languages(username: str):
    try:
        token = os.getenv("GITHUB_TOKEN")
        
        async with httpx.AsyncClient() as client:
            repos_r = await client.get(
                f"https://api.github.com/users/{username}/repos",
                params={"per_page": 20, "sort": "updated"},
                headers={"Authorization": f"Bearer {token}"},
                timeout=15.0
            )
            if repos_r.status_code != 200:
                return {"languages": [], "total_bytes": 0, "top_language": "Unknown"}
            
            repos = repos_r.json()
        
        async def fetch_lang(repo_name):
            try:
                # Use a fresh client or the instance if possible, but async gather with fresh is safer here
                async with httpx.AsyncClient() as c:
                    r = await c.get(
                        f"https://api.github.com/repos/{username}/{repo_name}/languages",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=5.0
                    )
                    return r.json() if r.status_code == 200 else {}
            except:
                return {}
        
        tasks = [fetch_lang(r["name"]) for r in repos[:15]]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        combined = {}
        for result in results:
            if isinstance(result, dict):
                for lang, bytes_count in result.items():
                    combined[lang] = combined.get(lang, 0) + bytes_count
        
        if not combined:
            return {"languages": [], "total_bytes": 0, "top_language": "Unknown"}
        
        total_bytes = sum(combined.values())
        
        COLORS = {
            "Python": "#3572A5", "JavaScript": "#f1e05a",
            "TypeScript": "#2b7489", "HTML": "#e34c26",
            "CSS": "#563d7c", "Java": "#b07219",
            "Go": "#00ADD8", "Rust": "#dea584",
            "Ruby": "#701516", "PHP": "#4F5D95",
            "Swift": "#ffac45", "Dart": "#00B4AB",
            "Shell": "#89e051", "Vue": "#41b883",
            "C++": "#f34b7d", "C": "#555555",
        }
        
        languages = sorted([
            {
                "name": lang,
                "bytes": count,
                "percentage": round((count / total_bytes) * 100, 1),
                "color": COLORS.get(lang, "#8b949e")
            }
            for lang, count in combined.items()
        ], key=lambda x: x["bytes"], reverse=True)
        
        return {
            "languages": languages[:10],
            "total_bytes": total_bytes,
            "top_language": languages[0]["name"] if languages else "Unknown"
        }
    except Exception as e:
        print(f"Languages error for {username}: {str(e)}")
        return {"languages": [], "total_bytes": 0, "top_language": "Unknown"}
