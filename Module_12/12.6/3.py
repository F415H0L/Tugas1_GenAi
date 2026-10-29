"""Extract unique named entities from a text corpus."""

from transformers import pipeline


ENTITY_TYPES = ("PERSON", "ORG", "LOC")


def extract_entities_from_corpus(texts: list[str]) -> dict[str, list[str]]:
    """Return unique PERSON, ORG, and LOC entities found across all texts."""
    ner = pipeline(
        task="ner",
        model="dbmdz/bert-large-cased-finetuned-conll03-english",
        aggregation_strategy="simple",
        device=-1,
    )
    entities: dict[str, list[str]] = {entity_type: [] for entity_type in ENTITY_TYPES}
    seen: dict[str, set[str]] = {entity_type: set() for entity_type in ENTITY_TYPES}

    for text in texts:
        if not isinstance(text, str):
            raise TypeError("Every item in texts must be a string.")

        for entity in ner(text):
            entity_type = entity["entity_group"]
            value = entity["word"].strip()
            if entity_type in entities and value and value not in seen[entity_type]:
                seen[entity_type].add(value)
                entities[entity_type].append(value)

    return entities


if __name__ == "__main__":
    corpus = [
        "Anthropic was founded in San Francisco by Dario Amodei.",
        "OpenAI is based in San Francisco and was co-founded by Sam Altman.",
        "Dario Amodei later discussed AI safety in New York.",
    ]
    print(extract_entities_from_corpus(corpus))