import json
import numpy as np

def analyze_skab():
    with open("results/skab_results.json", "r") as f:
        data = json.load(f)
    
    # In SKAB, deep learning models have scenario (original/noise), while Automata might not.
    # Actually, let's see how they are structured.
    # We want to group by model, and then by scenario.
    grouped = {}
    for entry in data:
        model = entry["model"]
        scenario = entry.get("scenario", "original") # if not present, assume original
        f1 = entry["metrics"]["f1"]
        
        if model not in grouped:
            grouped[model] = {}
        if scenario not in grouped[model]:
            grouped[model][scenario] = []
        grouped[model][scenario].append(f1)
        
    print("=== SKAB SUMMARY ===")
    for model, scs in grouped.items():
        print(f"Model: {model}")
        for sc, f1s in scs.items():
            mean = np.mean(f1s)
            std = np.std(f1s, ddof=1) if len(f1s) > 1 else 0.0
            print(f"  {sc}: {mean:.4f} ± {std:.4f} (count: {len(f1s)})")

def analyze_batadal():
    with open("results/batadal_results.json", "r") as f:
        data = json.load(f)
        
    grouped = {}
    for entry in data:
        model = entry["model"]
        scenario = entry.get("scenario", "original")
        f1 = entry["metrics"]["f1"]
        
        if model not in grouped:
            grouped[model] = {}
        if scenario not in grouped[model]:
            grouped[model][scenario] = []
        grouped[model][scenario].append(f1)
        
    print("\n=== BATADAL SUMMARY ===")
    for model, scs in grouped.items():
        print(f"Model: {model}")
        for sc, f1s in scs.items():
            mean = np.mean(f1s)
            std = np.std(f1s, ddof=1) if len(f1s) > 1 else 0.0
            print(f"  {sc}: {mean:.4f} ± {std:.4f} (count: {len(f1s)})")

analyze_skab()
analyze_batadal()
