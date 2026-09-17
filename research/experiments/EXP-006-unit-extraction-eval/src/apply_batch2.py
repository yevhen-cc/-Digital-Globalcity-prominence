"""Second gold batch: unlabeled sentences that already had ≥1 system unit."""
from __future__ import annotations

import csv
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1] / "gold"

SENT_GOLD = {
    "Tokyo__3d0d774d3af4": "traditional japanese home | residential neighborhood",
    "Tokyo__706ba9c05acb": "shibuya crossing",
    "Tokyo__851ebd85506a": "",
    "Tokyo__91efb797e798": "",
    "Tokyo__64308a97d5c6": "cultural park | zoo | aquarium",
    "Tokyo__941b3949bf97": "",
    "Seoul__c34266f64bf9": "gwanghwamun square",
    "Seoul__2ff366b810ce": "contemporary architecture | landmarks",
    "Seoul__6eab56596621": "",
    "Seoul__dfa906bd6f37": "railway transportation",
    "Paris__5f5bc4497834": "",
    "Paris__abe3593741d0": "",
    "Paris__a67a37917910": "daubigny museum",
    "Paris__873da3c7ab43": "opera bastille",
    "Berlin__dbcccf74b7fe": "tv tower | museum island | theatre",
    "Berlin__010cddc59a86": "historical buildings | modern architecture",
    "Berlin__4c0b2e92b833": "tree-lined streets | historic homes",
    "Berlin__618fedae469b": "",
    "Istanbul__0b4162853ad4": "",
    "Istanbul__621dd2f77b33": "",
    "Istanbul__61faf21a0741": "beautiful mosques",
    "Istanbul__101da03bd506": "",
    "Istanbul__e02f85978e34": "grand bazaar",
    "Dubai__6b10c32c0df8": "",
    "Dubai__e6f081d3b143": "gold souk",
    "Dubai__de4334152858": "",
    "Dubai__5bd425b586d6": "",
    "Dubai__5d58a6d4825e": "",
    "Dubai__a80d04464ab6": "",
    "Cairo__12a07ff5f766": "park mall",
    "Cairo__c299e9163bf7": "",
    "Cairo__a28af8eb80a9": "pyramids",
    "Cairo__7dc1c71ffe43": "hanging church",
    "Cairo__39a9d5d7350d": "medieval citadels | modern skyscrapers",
    "Cairo__5b5edadf6b9c": "",
    "São_Paulo__938ca2d9c3f7": "",
    "São_Paulo__2c1764f7518d": "traditional brazilian ingredients",
    "São_Paulo__5ce07a8c0433": "community center",
    "São_Paulo__339cfe0a0465": "residential building",
    "Santiago__04412f9b3a8e": "",
}


def main() -> None:
    path = GOLD / "sentences_to_annotate.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys())
    n = 0
    for r in rows:
        if r["sent_id"] not in SENT_GOLD:
            continue
        r["gold_status"] = "labeled"
        r["gold_units"] = SENT_GOLD[r["sent_id"]]
        r["annotator"] = "annotator_a_pilot"
        n += 1
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"batch2 labeled={n}")


if __name__ == "__main__":
    main()
