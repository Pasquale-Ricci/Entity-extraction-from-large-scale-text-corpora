"""Tag set di MultiNERD: unica fonte di verità (sostituisce labels.json).

L'ordine deve coincidere con gli id di `ner_tags` nel dataset. Verifica che sia
uguale a MULTINERD_LABELS del tuo labels.json (31 etichette).
"""

ENTITY_TYPES = [
    "PER", "ORG", "LOC", "ANIM", "BIO", "CEL", "DIS", "EVE",
    "FOOD", "INST", "MEDIA", "MYTH", "PLANT", "TIME", "VEHI",
]
LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
assert len(LABELS) == 31

# Descrizioni usate nel prompt dell'LLM
TYPE_DESCRIPTIONS = {
    "PER": "people, including fictional characters",
    "ORG": "organizations: companies, institutions, sports teams, political parties",
    "LOC": "locations: countries, cities, regions, rivers, mountains, buildings",
    "ANIM": "animals: species, breeds, individual animals",
    "BIO": "biological entities that are not animals or plants: genes, proteins, bacteria, viruses",
    "CEL": "celestial bodies: planets, stars, galaxies, moons",
    "DIS": "diseases and medical conditions",
    "EVE": "events: wars, battles, sports competitions, festivals, conferences",
    "FOOD": "foods and beverages",
    "INST": "instruments: musical and scientific instruments, tools",
    "MEDIA": "titles of media works: books, films, songs, TV shows, newspapers, video games",
    "MYTH": "mythological and religious entities: gods, mythical creatures",
    "PLANT": "plants and plant species",
    "TIME": "well-defined time spans: eras, historical periods, centuries, years, important days (NOT months or weekdays)",
    "VEHI": "vehicles: specific models and makes of cars, ships, aircraft, trains",
}
