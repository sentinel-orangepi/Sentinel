# test_live.py
# Run alongside main.py to see expected vs actual signals
# python test_live.py

SCENARIOS = [
    {
        "name":     "A9 — Loitering",
        "action":   "Stand still in frame for 35 seconds. Don't move.",
        "expected": ["A9", "A5"],
        "fires_at": "35s",
    },
    {
        "name":     "A2 — Dwell near entry",
        "action":   "Stand close to the bottom-centre of frame for 20 seconds.",
        "expected": ["A2"],
        "fires_at": "15s",
    },
    {
        "name":     "A2+ — Extended dwell",
        "action":   "Stand close to the bottom-centre of frame for 65 seconds.",
        "expected": ["A2+", "A9", "A5"],
        "fires_at": "60s",
    },
    {
        "name":     "A3 — Circling approach",
        "action":   "Walk in a wide circle or zigzag rather than straight toward camera.",
        "expected": ["A3"],
        "fires_at": "~10s of movement",
    },
    {
        "name":     "A4 — Approach-retreat",
        "action":   "Walk toward camera, stop, walk back. Repeat twice.",
        "expected": ["A4", "A4+"],
        "fires_at": "2nd reversal",
    },
    {
        "name":     "A7 — Velocity spike",
        "action":   "Walk slowly, then run suddenly toward the camera.",
        "expected": ["A7"],
        "fires_at": "On sprint",
    },
    {
        "name":     "A12 — Group",
        "action":   "Two people enter frame together.",
        "expected": ["A12"],
        "fires_at": "Immediately",
    },
    {
        "name":     "B1 — Elongated object",
        "action":   "Walk in holding a baseball bat, umbrella, or long stick.",
        "expected": ["B1"],
        "fires_at": "Immediately (COCO: baseball bat)",
    },
    {
        "name":     "B2 — Bag arrival",
        "action":   "Walk in carrying a backpack. Stay in frame.",
        "expected": ["B2"],
        "fires_at": "Immediately (COCO: backpack)",
    },
    {
        "name":     "B4 — Weapon",
        "action":   "Hold a kitchen knife visibly in front of camera.",
        "expected": ["B4"],
        "fires_at": "Immediately (COCO: knife) — needs conf > 0.65",
    },
    {
        "name":     "B9 — Filming",
        "action":   "Hold your phone up pointing at the camera.",
        "expected": ["B9"],
        "fires_at": "Immediately (COCO: cell phone)",
    },
    {
        "name":     "C1 — Face occlusion",
        "action":   "Pull a hoodie up or hold a scarf across your face.",
        "expected": ["C1"],
        "fires_at": "3 confirmed frames",
    },
    {
        "name":     "C3 — All dark",
        "action":   "Wear all black clothing in normal lighting.",
        "expected": ["C3"],
        "fires_at": "3 confirmed frames",
    },
    {
        "name":     "G1 — 5+ signals",
        "action":   "Hoodie up, carry backpack, stand still near entry for 35s, approach and retreat twice.",
        "expected": ["C1", "B2", "A9", "A5", "A4", "A2"],
        "fires_at": "G1 composite floor=60 triggers",
    },
    {
        "name":     "G4 — de Becker PIN stack",
        "action":   "All five: stand still (A5), look around (A6), linger (A9), approach-retreat (A4), avoid camera (A10).",
        "expected": ["A4","A5","A6","A9","A10"],
        "fires_at": "G4 floor=85 → CRITICAL",
        "note":     "A6 and A10 need training — partial stack still scores HIGH",
    },
]

if __name__ == "__main__":
    for i, s in enumerate(SCENARIOS):
        print(f"\n{'─'*60}")
        print(f"[{i+1:02d}] {s['name']}")
        print(f"     ACTION:   {s['action']}")
        print(f"     EXPECT:   {s['expected']}")
        print(f"     FIRES AT: {s['fires_at']}")
        if "note" in s:
            print(f"     NOTE:     {s['note']}")
    print(f"\n{'─'*60}")
    print(f"Total scenarios: {len(SCENARIOS)}")