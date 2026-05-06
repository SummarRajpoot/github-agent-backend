from fastapi import APIRouter, HTTPException, Body
from typing import List
from services.monitor_service import monitored_users, user_snapshots, get_user_snapshot, detect_changes

router = APIRouter()

@router.post("/add")
async def add_monitor(payload: dict = Body(...)):
    username = payload.get("username")
    if not username:
        raise HTTPException(status_code=400, detail="Username is required")
    
    if len(monitored_users) >= 5:
        raise HTTPException(status_code=400, detail="Maximum of 5 users can be monitored simultaneously")

    try:
        snapshot = await get_user_snapshot(username)
        monitored_users[username] = {"added_at": snapshot["snapshot_at"]}
        user_snapshots[username] = snapshot
        return {"success": True, "message": f"Now monitoring @{username}", "snapshot": snapshot}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/remove/{username}")
async def remove_monitor(username: str):
    if username in monitored_users:
        del monitored_users[username]
    if username in user_snapshots:
        del user_snapshots[username]
    return {"success": True}

@router.get("/list")
async def list_monitored():
    return {
        "monitored": [
            {**monitored_users[u], "username": u, "data": user_snapshots[u]}
            for u in monitored_users
        ],
        "total": len(monitored_users)
    }

@router.get("/changes/{username}")
async def check_changes(username: str):
    if username not in user_snapshots:
        raise HTTPException(status_code=404, detail="User is not being monitored")
    
    try:
        old_snapshot = user_snapshots[username]
        new_snapshot = await get_user_snapshot(username)
        
        changes = await detect_changes(username, old_snapshot, new_snapshot)
        user_snapshots[username] = new_snapshot
        
        return {"username": username, "changes": changes, "snapshot": new_snapshot}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/all-changes")
async def check_all_changes():
    all_changes = []
    
    for username in list(monitored_users.keys()):
        try:
            old_snapshot = user_snapshots[username]
            new_snapshot = await get_user_snapshot(username)
            changes = await detect_changes(username, old_snapshot, new_snapshot)
            user_snapshots[username] = new_snapshot
            all_changes.extend(changes)
        except:
            continue
            
    return {"total_changes": len(all_changes), "changes": all_changes}
