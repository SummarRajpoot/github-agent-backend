from datetime import datetime, timezone, timedelta
from typing import Dict, List, Any

def calculate_score(profile: Dict[str, Any], repos: List[Dict[str, Any]]) -> Dict[str, Any]:
    # 1. Activity Score (25 points)
    activity = 0
    now = datetime.now(timezone.utc)
    
    # Check repos for latest update
    latest_update = None
    for repo in repos:
        updated_at_str = repo.get("updated_at")
        if updated_at_str:
            updated_at = datetime.fromisoformat(updated_at_str.replace("Z", "+00:00"))
            if latest_update is None or updated_at > latest_update:
                latest_update = updated_at
    
    if latest_update:
        days_diff = (now - latest_update).days
        if days_diff <= 7:
            activity = 25  # 10 (30 days) + 15 (7 days)
        elif days_diff <= 30:
            activity = 10

    # 2. Popularity Score (25 points)
    total_stars = sum(repo.get("stargazers_count", 0) for repo in repos)
    popularity = min(25, total_stars // 10)

    # 3. Consistency Score (25 points)
    # Total public repos / 5 (max 15)
    public_repos_count = profile.get("public_repos", 0)
    consistency_base = min(15, public_repos_count // 5)
    
    # Bonuses
    bio_bonus = 3 if profile.get("bio") else 0
    blog_bonus = 3 if profile.get("blog") else 0
    location_bonus = 2 if profile.get("location") else 0
    avatar_bonus = 2 if profile.get("avatar_url") else 0
    
    consistency = consistency_base + bio_bonus + blog_bonus + location_bonus + avatar_bonus

    # 4. Community Score (25 points)
    # followers / 10 (max 15)
    followers = profile.get("followers", 0)
    followers_score = min(15, followers // 10)
    
    following_bonus = 5 if profile.get("following", 0) > 0 else 0
    gists_bonus = 5 if profile.get("public_gists", 0) > 0 else 0
    
    community = followers_score + following_bonus + gists_bonus

    total_score = activity + popularity + consistency + community
    
    # Grade
    if total_score >= 90: grade = "A+"
    elif total_score >= 80: grade = "A"
    elif total_score >= 70: grade = "B"
    elif total_score >= 60: grade = "C"
    else: grade = "D"
    
    # Badge
    if total_score >= 90: badge = "🏆 Legend"
    elif total_score >= 80: badge = "⭐ Expert"
    elif total_score >= 70: badge = "🚀 Rising Star"
    elif total_score >= 60: badge = "💪 Active Dev"
    else: badge = "🌱 Growing"

    return {
        "total_score": total_score,
        "grade": grade,
        "breakdown": {
            "activity": activity,
            "popularity": popularity,
            "consistency": consistency,
            "community": community
        },
        "badge": badge
    }
