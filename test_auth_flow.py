"""Test full auth flow: register → login → protected route."""
import json
import urllib.request

BASE = "http://127.0.0.1:8000/api/v1"

def post(path, data):
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        r = urllib.request.urlopen(req)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            body = json.loads(body)
        except:
            pass
        return e.code, body

def get(path, token=None):
    req = urllib.request.Request(f"{BASE}{path}")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        r = urllib.request.urlopen(req)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            body = json.loads(body)
        except:
            pass
        return e.code, body

# 1. Register
print("=" * 60)
print("1. REGISTER USER")
status, body = post("/auth/register", {
    "email": "test@thermalguard.ai",
    "password": "SecurePass123!",
    "full_name": "Test Engineer",
})
print(f"   Status: {status}")
print(f"   Response: {json.dumps(body, indent=2, default=str)[:300]}")

# 2. Login
print("\n2. LOGIN")
status, body = post("/auth/login", {
    "email": "test@thermalguard.ai",
    "password": "SecurePass123!",
})
print(f"   Status: {status}")
if status == 200:
    access_token = body["access_token"]
    print(f"   Token type: {body['token_type']}")
    print(f"   Expires in: {body['expires_in']}s")
    print(f"   Access token: {access_token[:50]}...")
else:
    print(f"   ERROR: {body}")
    exit(1)

# 3. Hit protected route (GET /auth/me)
print("\n3. PROTECTED ROUTE: GET /auth/me")
status, body = get("/auth/me", token=access_token)
print(f"   Status: {status}")
print(f"   Response: {json.dumps(body, indent=2, default=str)[:300]}")

# 4. Try without token (should fail)
print("\n4. PROTECTED ROUTE WITHOUT TOKEN (should 401/403)")
status, body = get("/auth/me")
print(f"   Status: {status}")
print(f"   Response: {body}")

# 5. Try duplicate registration (should 409)
print("\n5. DUPLICATE REGISTRATION (should 409)")
status, body = post("/auth/register", {
    "email": "test@thermalguard.ai",
    "password": "AnotherPass456!",
    "full_name": "Duplicate User",
})
print(f"   Status: {status}")
print(f"   Response: {body}")

# 6. Health check (DB should now be connected)
print("\n6. HEALTH CHECK")
req = urllib.request.Request("http://127.0.0.1:8000/health")
r = urllib.request.urlopen(req)
print(f"   Status: {r.status}")
print(f"   Response: {json.loads(r.read())}")

print("\n" + "=" * 60)
print("AUTH FLOW TEST COMPLETE")
