import asyncio
import httpx
import os
from datetime import datetime
from typing import Dict, List

# In-memory storage for monitored users
monitored_users: Dict[str, dict] = {}
user_snapshots: Dict[str, dict] = {}

async def get_user_snapshot(username: str) -> dict:
    token = os.getenv("GITHUB_TOKEN")
    headers = {"Authorization": f"token {token}"} if token else {}
    
    async with httpx.AsyncClient() as client:
        # Get profile
        profile_r = await client.get(
            f"https://api.github.com/users/{username}",
            headers=headers,
            timeout=10.0
        )
        # Get repos
        repos_r = await client.get(
            f"https://api.github.com/users/{username}/repos",
            params={"sort": "updated", "per_page": 30},
            headers=headers,
            timeout=10.0
        )
        
        profile = profile_r.json() if profile_r.status_code == 200 else {}
        repos = repos_r.json() if repos_r.status_code == 200 else []
        
        return {
            "username": username,
            "public_repos": profile.get("public_repos", 0),
            "followers": profile.get("followers", 0),
            "following": profile.get("following", 0),
            "avatar_url": profile.get("avatar_url", ""),
            "repo_names": [r["name"] for r in repos],
            "repo_count": len(repos),
            "latest_repo": repos[0]["name"] if repos else None,
            "latest_update": repos[0]["updated_at"] if repos else None,
            "total_stars": sum(r.get("stargazers_count", 0) for r in repos),
            "snapshot_at": datetime.utcnow().isoformat()
        }

async def detect_changes(username: str, old: dict, new: dict) -> List[dict]:
    changes = []
    
    # New repo created
    old_repos = set(old.get("repo_names", []))
    new_repos = set(new.get("repo_names", []))
    created = new_repos - old_repos
    for repo in created:
        changes.append({
            "username": username,
            "type": "new_repo",
            "icon": "📦",
            "title": f"New Repository Created",
            "message": f"@{username} just created '{repo}'",
            "timestamp": datetime.utcnow().isoformat(),
            "severity": "info",
            "repo": repo
        })
    
    # Followers change
    follower_diff = new.get("followers", 0) - old.get("followers", 0)
    if follower_diff > 0:
        changes.append({
            "username": username,
            "type": "followers_gained",
            "icon": "👥",
            "title": "Followers Increased",
            "message": f"@{username} gained {follower_diff} new followers",
            "timestamp": datetime.utcnow().isoformat(),
            "severity": "success"
        })
    elif follower_diff < 0:
        changes.append({
            "username": username,
            "type": "followers_lost",
            "icon": "📉",
            "title": "Followers Decreased",
            "message": f"@{username} lost {abs(follower_diff)} followers",
            "timestamp": datetime.utcnow().isoformat(),
            "severity": "warning"
        })
    
    # Stars change
    star_diff = new.get("total_stars", 0) - old.get("total_stars", 0)
    if star_diff > 0:
        changes.append({
            "username": username,
            "type": "stars_gained",
            "icon": "⭐",
            "title": "New Stars Received",
            "message": f"@{username} received {star_diff} new stars",
            "timestamp": datetime.utcnow().isoformat(),
            "severity": "success"
        })
    
    # Repo updated
    if (new.get("latest_update") != old.get("latest_update") and
            new.get("latest_repo") in old_repos):
        changes.append({
            "username": username,
            "type": "repo_updated",
            "icon": "🔄",
            "title": "Repository Updated",
            "message": f"@{username} pushed to '{new.get('latest_repo')}'",
            "timestamp": datetime.utcnow().isoformat(),
            "severity": "info",
            "repo": new.get('latest_repo')
        })
    
    return changes
