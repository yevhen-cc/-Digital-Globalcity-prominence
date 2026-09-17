"""Apply Annotator A (first-pass) labels. Re-run after sample_eval.py.

Labels follow GUIDELINES.md. This is a single-annotator pilot, not dual-kappa.
"""
from __future__ import annotations

import csv
from pathlib import Path

GOLD = Path(__file__).resolve().parents[1] / "gold"

# unit_id -> (label, notes)
UNIT_LABELS: dict[str, tuple[str, str]] = {
    "Tokyo__rank065__3ea64b1f__u009": ("FP-span", "cut from neighborhood food culture"),
    "Tokyo__rank086__a9ecf50a__u002": ("FP-boilerplate", "affordable prices not urban object"),
    "Tokyo__rank098__c7611d3e__u019": ("FP-form", "concatenated venue list not one NP"),
    "Tokyo__rank052__dad90fc9__u001": ("FP-form", "famous cities such"),
    "Tokyo__rank023__81ea2212__u006": ("TP", "traditional food"),
    "Tokyo__rank100__c4e6c659__u003": ("TP", "tower"),
    "Tokyo__rank010__a503604f__u113": ("TP", "restaurants"),
    "Tokyo__rank001__8d5e7013__u060": ("FP-span", "ministry title Land Infrastructure Transport"),
    "Tokyo__rank012__0cf6c3c9__u102": ("FP-form", "garden garden"),
    "Tokyo__rank051__0d7b0b81__u031": ("FP-form", "relative clause which includes"),
    "Seoul__rank028__5b60724d__u020": ("TP", "temple cuisine"),
    "Seoul__rank040__4364d461__u032": ("TP", "shopping streets"),
    "Seoul__rank049__c3b0d33d__u008": ("FP-form", "located leftover"),
    "Seoul__rank045__0bbfdc8f__u014": ("FP-form", "next leftover"),
    "Seoul__rank047__43f193a8__u019": ("TP", "traditional village"),
    "Seoul__rank020__6a15d170__u031": ("FP-boilerplate", "futuristic design not urban object"),
    "Seoul__rank003__9a31f004__u063": ("FP-form", "has had leftover"),
    "Seoul__rank094__ccf5838f__u109": ("FP-form", "located leftover"),
    "Seoul__rank100__996ba0ab__u123": ("FP-form", "among leftover"),
    "Seoul__rank004__77b9d710__u002": ("FP-boilerplate", "historical texts not city impression"),
    "Paris__rank052__b6fc7db2__u048": ("TP", "religious relics in chapel"),
    "Paris__rank087__76045693__u035": ("TP", "catacombs ossuaries"),
    "Paris__rank052__b6fc7db2__u024": ("FP-form", "including giant leftover"),
    "Paris__rank070__2a24c35a__u050": ("FP-form", "there leftover"),
    "Paris__rank011__2814342c__u001": ("FP-boilerplate", "Provence vineyards not Paris urban"),
    "Paris__rank047__37f1b18e__u049": ("FP-form", "including bistros leftover"),
    "Paris__rank073__d401bac9__u032": ("FP-span", "cafe truncated at encoding"),
    "Paris__rank011__bc4fde5b__u039": ("TP", "market streets"),
    "Paris__rank019__04b7bb6e__u099": ("FP-form", "people not urban object"),
    "Paris__rank009__1b07e3a1__u014": ("TP", "elegant terraces"),
    "Berlin__rank051__3277b0fe__u010": ("TP", "street restaurants"),
    "Berlin__rank091__d49da2a4__u004": ("TP", "jewish museum"),
    "Berlin__rank039__2e6fb27b__u000": ("FP-form", "erase leftover"),
    "Berlin__rank013__7c622adc__u004": ("FP-boilerplate", "street scene photo caption"),
    "Berlin__rank064__c0972776__u049": ("TP", "wall painting as landmark"),
    "Berlin__rank068__6f89289b__u039": ("FP-boilerplate", "degree program names"),
    "Berlin__rank024__cd7d949c__u002": ("TP", "underground clubs"),
    "Berlin__rank054__bcd056ba__u022": ("TP", "medieval town"),
    "Berlin__rank008__f87bf0f4__u048": ("FP-form", "person name"),
    "Berlin__rank028__b8aed707__u026": ("FP-boilerplate", "historical epochs abstract"),
    "Istanbul__rank025__cb50fe40__u022": ("TP", "street food"),
    "Istanbul__rank088__df99fab6__u000": ("TP", "street art"),
    "Istanbul__rank051__e1a6edd4__u027": ("FP-boilerplate", "religious holidays"),
    "Istanbul__rank021__ce76019b__u001": ("FP-boilerplate", "cultural heritage slogan"),
    "Istanbul__rank042__2cb7eae4__u040": ("FP-boilerplate", "shopping hub empty tail"),
    "Istanbul__rank058__2ef3c6a5__u007": ("FP-form", "publisher name"),
    "Istanbul__rank090__7d34457d__u010": ("FP-form", "worthy leftover"),
    "Istanbul__rank075__229913bd__u078": ("TP", "shopping districts"),
    "Istanbul__rank029__f1bde948__u006": ("FP-form", "were leftover"),
    "Istanbul__rank044__cb69a792__u040": ("FP-form", "which leftover"),
    "Dubai__rank073__44b3240e__u014": ("FP-boilerplate", "wide array empty"),
    "Dubai__rank038__29da4425__u005": ("TP", "skyscrapers landmarks"),
    "Dubai__rank026__7734f79e__u034": ("TP", "islamic court as urban institution"),
    "Dubai__rank047__c91ae79d__u031": ("FP-form", "that count leftover"),
    "Dubai__rank034__5e07f695__u006": ("FP-form", "including leftover"),
    "Dubai__rank031__47bcf0a9__u011": ("FP-boilerplate", "islamic sects not urban"),
    "Dubai__rank059__3a74a4c9__u014": ("FP-boilerplate", "industrial units for rent listing"),
    "Dubai__rank024__06e6833b__u010": ("TP", "modern buildings"),
    "Dubai__rank081__985d2c27__u022": ("FP-form", "that builds leftover"),
    "Dubai__rank044__1bd5c887__u013": ("FP-boilerplate", "local consumption"),
    "Cairo__rank086__5bca235a__u000": ("FP-boilerplate", "tourism industry abstract"),
    "Cairo__rank099__2d914a7a__u001": ("TP", "public squares"),
    "Cairo__rank085__ceee9a0b__u064": ("TP", "historic buildings"),
    "Cairo__rank026__7eca2990__u140": ("FP-boilerplate", "spectacular views empty tail"),
    "Cairo__rank007__7adb5de3__u080": ("FP-form", "agency name plus pay"),
    "Cairo__rank072__38f8adb0__u135": ("TP", "private hospitals"),
    "Cairo__rank013__d8c4b27e__u027": ("FP-boilerplate", "interior decoration"),
    "Cairo__rank044__78997ca8__u012": ("FP-boilerplate", "educational attainment abstract"),
    "Cairo__rank003__26126eea__u065": ("FP-form", "needs increased leftover"),
    "Cairo__rank020__b97571dd__u093": ("FP-boilerplate", "springs in Egypt not Cairo urban"),
    "São_Paulo__rank063__dcef5b85__u012": ("FP-form", "person/guide not urban"),
    "São_Paulo__rank010__698550df__u003": ("FP-form", "sao leftover city name"),
    "São_Paulo__rank040__0523adac__u017": ("FP-form", "there leftover plus empty city"),
    "São_Paulo__rank088__d4c6afd1__u012": ("FP-boilerplate", "urban development abstract"),
    "São_Paulo__rank043__1c662d9d__u064": ("FP-boilerplate", "cultural hub empty tail"),
    "São_Paulo__rank100__f269400e__u004": ("FP-boilerplate", "book title not a church in the city"),
    "São_Paulo__rank007__0bfc1e53__u098": ("FP-boilerplate", "hotel breakfast fruit"),
    "São_Paulo__rank003__a4829780__u005": ("FP-form", "iphan leftover"),
    "São_Paulo__rank042__46ac743f__u000": ("FP-form", "untranslated Portuguese fragment"),
    "São_Paulo__rank052__4b218341__u000": ("FP-form", "adjective pair fragment"),
    "Santiago__rank004__77b0960f__u002": ("FP-form", "there leftover"),
    "Santiago__rank012__d6d354d5__u016": ("TP", "colonial building"),
    "Santiago__rank060__7c844517__u020": ("FP-form", "clouding leftover"),
    "Santiago__rank064__649e5006__u009": ("FP-form", "that keep leftover"),
    "Santiago__rank075__6e074089__u018": ("FP-form", "has taken leftover"),
    "Santiago__rank044__9e65244e__u033": ("FP-form", "known leftover"),
    "Santiago__rank043__7f3cd960__u015": ("FP-form", "close leftover hostel listing"),
    "Santiago__rank063__224e6561__u039": ("FP-form", "grew accordingly leftover"),
    "Santiago__rank088__41c08301__u022": ("FP-boilerplate", "Chinchorro not Santiago urban"),
    "Santiago__rank048__0833384c__u001": ("FP-form", "that provides leftover"),
    "Barcelona__rank002__38940532__u043": ("TP", "world-class dining"),
    "Barcelona__rank058__a6df7740__u002": ("TP", "coastal zone"),
    "Barcelona__rank057__0fffad4a__u008": ("TP", "open-air museum"),
    "Barcelona__rank074__0aa27046__u000": ("FP-boilerplate", "authentic space empty"),
    "Barcelona__rank066__6088c533__u004": ("FP-form", "located about leftover"),
    "Barcelona__rank061__3a39d6bb__u021": ("TP", "neighborhood festivals"),
    "Barcelona__rank056__140d76a9__u002": ("TP", "gastronomic center"),
    "Barcelona__rank060__86116dda__u037": ("TP", "street art"),
    "Barcelona__rank031__e4c01fff__u001": ("FP-boilerplate", "industrial settings not city"),
    "Barcelona__rank060__86116dda__u040": ("FP-form", "past leftover"),
}

# sent_id -> gold_units pipe string (empty = no impression phrase)
SENT_GOLD: dict[str, str] = {
    "Tokyo__68676f876857": "",
    "Tokyo__5e994726678b": "",
    "Tokyo__d4bfcb12256e": "",
    "Tokyo__bde213923305": "street food | old streets",
    "Seoul__75015b90214f": "lotte tower",
    "Seoul__b43003c47c0b": "",
    "Seoul__0b8c6941ddc1": "",
    "Seoul__ff3a9fa2d0d3": "grilled pork belly | meat restaurants",
    "Paris__0953caeaa411": "",
    "Paris__b18579a4f004": "",
    "Paris__f43017455381": "",
    "Paris__768c881b6aeb": "metro stations",
    "Berlin__ed24360d8718": "",
    "Berlin__6316f6473782": "",
    "Berlin__2d80b818a8aa": "individual shops | restaurants",
    "Berlin__a8a921f591d0": "museum island | reichstag building",
    "Istanbul__0cd4bb133285": "historic sultanahmet neighbourhood",
    "Istanbul__23a46e989cd2": "",
    "Istanbul__8e3a5fb0dcdb": "",
    "Istanbul__c279273642c8": "",
    "Dubai__f78f15cb3623": "historical attractions",
    "Dubai__e6deaf005ff8": "",
    "Dubai__8233cd49af59": "",
    "Dubai__30e394bc02fe": "residential area | apartments | palaces",
    "Cairo__1f1d65c72e4a": "informal settlements",
    "Cairo__db78dd134c5b": "",
    "Cairo__c7e455bf7c63": "mosques | hammams | medersa",
    "Cairo__223600bfc752": "mosque",
    "São_Paulo__98f6d2d22fb4": "",
    "São_Paulo__de5adb792616": "",
    "São_Paulo__bf42d972fc03": "",
    "São_Paulo__d4546c99afee": "",
    "Santiago__8e51868c9ca4": "",
    "Santiago__55f5c9d2304f": "",
    "Santiago__7ce5d82fbe94": "",
    "Santiago__cb82be32024e": "",
    "Barcelona__4102a5e1b34d": "gracia neighborhood",
    "Barcelona__89799e23d352": "food stand",
    "Barcelona__f9b406bf7ae6": "",
    "Barcelona__2948c3bf2296": "",
}


def rewrite(path: Path, update_row) -> None:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    for r in rows:
        update_row(r)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    units_path = GOLD / "units_to_annotate.csv"
    sents_path = GOLD / "sentences_to_annotate.csv"

    def upd_u(r: dict) -> None:
        lab = UNIT_LABELS.get(r["unit_id"])
        if not lab:
            return
        r["label"], r["notes"] = lab
        r["annotator"] = "annotator_a_pilot"

    def upd_s(r: dict) -> None:
        if r["sent_id"] not in SENT_GOLD:
            return
        r["gold_status"] = "labeled"
        r["gold_units"] = SENT_GOLD[r["sent_id"]]
        r["annotator"] = "annotator_a_pilot"

    rewrite(units_path, upd_u)
    rewrite(sents_path, upd_s)
    n_u = sum(1 for v in UNIT_LABELS)
    n_s = sum(1 for v in SENT_GOLD)
    print(f"labeled units={n_u} sentences_pilot={n_s}")


if __name__ == "__main__":
    main()
