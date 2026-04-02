"""
API-Sports Key Tester
─────────────────────
Run this to confirm your key works across all sport endpoints
before wiring it into VOLTA.

Usage:
    python3 test_apisports_key.py --key YOUR_KEY_HERE

Or set APISPORTS_KEY in your .env and run:
    python3 test_apisports_key.py
"""

import argparse
import json
import os
import sys
import time

try:
    import requests
except ImportError:
    print("ERROR: 'requests' not installed. Run: pip install requests")
    sys.exit(1)

# ── Sport endpoints to test ──────────────────────────────────────────────────

SPORTS = [
    {
        "name":     "Football / Soccer",
        "base_url": "https://v3.football.api-sports.io",
        "status":   "/status",
        "live":     "/fixtures?live=all",
    },
    {
        "name":     "Basketball (intl)",
        "base_url": "https://v1.basketball.api-sports.io",
        "status":   "/status",
        "live":     "/games?live=all",
    },
    {
        "name":     "NBA",
        "base_url": "https://v2.nba.api-sports.io",
        "status":   "/status",
        "live":     "/games?live=all",
    },
    {
        "name":     "Baseball / MLB",
        "base_url": "https://v1.baseball.api-sports.io",
        "status":   "/status",
        "live":     "/games?live=all",
    },
    {
        "name":     "NFL & NCAA",
        "base_url": "https://v1.american-football.api-sports.io",
        "status":   "/status",
        "live":     "/games?live=all",
    },
    {
        "name":     "Hockey / NHL",
        "base_url": "https://v1.hockey.api-sports.io",
        "status":   "/status",
        "live":     "/games?live=all",
    },
]

# ── Colours ──────────────────────────────────────────────────────────────────

GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):    print(f"  {GREEN}✓{RESET} {msg}")
def fail(msg):  print(f"  {RED}✗{RESET} {msg}")
def warn(msg):  print(f"  {YELLOW}!{RESET} {msg}")


# ── Test runner ───────────────────────────────────────────────────────────────

def test_sport(sport: dict, api_key: str) -> dict:
    name     = sport["name"]
    base_url = sport["base_url"]
    headers  = {"x-apisports-key": api_key}

    result = {
        "sport":          name,
        "status_ok":      False,
        "live_ok":        False,
        "requests_used":  None,
        "requests_limit": None,
        "live_count":     0,
        "error":          None,
    }

    # ── 1. Status check ──────────────────────────────────────────────────────
    try:
        resp = requests.get(
            base_url + sport["status"],
            headers=headers,
            timeout=8,
        )
        if resp.status_code == 401:
            result["error"] = "Invalid API key (401)"
            return result
        if resp.status_code == 403:
            result["error"] = "Sport not activated on your account (403)"
            return result
        if resp.status_code != 200:
            result["error"] = f"HTTP {resp.status_code}"
            return result

        data = resp.json()
        errors = data.get("errors", {})
        if errors:
            result["error"] = str(errors)
            return result

        account = data.get("response", {}).get("account", {})
        reqs    = data.get("response", {}).get("requests", {})
        result["status_ok"]      = True
        result["requests_used"]  = reqs.get("current", "?")
        result["requests_limit"] = reqs.get("limit_day", "?")

    except requests.exceptions.ConnectionError:
        result["error"] = "Connection failed — check your internet"
        return result
    except requests.exceptions.Timeout:
        result["error"] = "Timeout — API did not respond in 8s"
        return result
    except Exception as exc:
        result["error"] = f"Unexpected error: {exc}"
        return result

    # ── 2. Live scores check ─────────────────────────────────────────────────
    try:
        time.sleep(0.5)  # be gentle with rate limits
        resp = requests.get(
            base_url + sport["live"],
            headers=headers,
            timeout=8,
        )
        if resp.status_code == 200:
            data = resp.json()
            errors = data.get("errors", {})
            if not errors:
                result["live_ok"]    = True
                result["live_count"] = len(data.get("response", []))

    except Exception:
        pass  # live endpoint failure is non-critical — status check is what matters

    return result


def main():
    parser = argparse.ArgumentParser(description="Test API-Sports key across all sport endpoints")
    parser.add_argument("--key", default="", help="Your API-Sports key")
    args = parser.parse_args()

    api_key = args.key or os.getenv("APISPORTS_KEY", "").strip()

    if not api_key:
        # Try reading from .env file
        env_path = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_path):
            with open(env_path) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("APISPORTS_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break

    if not api_key:
        print(f"{RED}ERROR:{RESET} No API key found.")
        print("  Either pass it with --key YOUR_KEY")
        print("  or set APISPORTS_KEY=your_key in your .env file")
        sys.exit(1)

    masked = api_key[:6] + "..." + api_key[-4:] if len(api_key) > 10 else "***"
    print(f"\n{BOLD}API-Sports Key Test{RESET}")
    print(f"Key: {masked}")
    print("─" * 50)

    all_pass = True
    results  = []

    for sport in SPORTS:
        print(f"\n{BOLD}{sport['name']}{RESET}")
        r = test_sport(sport, api_key)
        results.append(r)

        if r["error"]:
            fail(f"FAILED — {r['error']}")
            all_pass = False
        else:
            if r["status_ok"]:
                ok(f"Key valid  |  used {r['requests_used']}/{r['requests_limit']} requests today")
            if r["live_ok"]:
                if r["live_count"] > 0:
                    ok(f"Live endpoint working  |  {r['live_count']} live game(s) right now")
                else:
                    warn(f"Live endpoint working  |  0 live games right now (normal if off-season)")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'─' * 50}")
    passed = sum(1 for r in results if not r["error"])
    total  = len(results)

    if all_pass:
        print(f"{GREEN}{BOLD}All {total}/{total} sports passed.{RESET} Key is valid and ready to use in VOLTA.")
    else:
        print(f"{YELLOW}{BOLD}{passed}/{total} sports passed.{RESET}")
        print("\nFailed sports:")
        for r in results:
            if r["error"]:
                print(f"  {RED}✗{RESET}  {r['sport']}  →  {r['error']}")
        print("\nFor failed sports, go to api-sports.io → Dashboard → activate that sport on your account.")

    print()


if __name__ == "__main__":
    main()
