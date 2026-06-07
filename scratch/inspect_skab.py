import json
with open("results/skab_results.json", "r") as f:
    data = json.load(f)

print("SKAB Keys and structure of first 3 entries:")
for i in range(min(5, len(data))):
    entry = data[i]
    print(f"Index {i}: model={entry.get('model')}, seed={entry.get('seed')}, fold={entry.get('fold')}, scenario={entry.get('scenario')}")

print("\nAll unique models in SKAB results:")
print(set(entry.get('model') for entry in data))

print("\nModel details:")
for m in set(entry.get('model') for entry in data):
    subset = [e for e in data if e.get('model') == m]
    print(f"Model: {m}, entries count: {len(subset)}")
    scenarios = set(e.get('scenario') for e in subset)
    print(f"  Scenarios present: {scenarios}")
