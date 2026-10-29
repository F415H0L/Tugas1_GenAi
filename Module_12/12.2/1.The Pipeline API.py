import re

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline


# Text classification (sentiment analysis).
classifier = pipeline(
    task="text-classification",
    model="distilbert-base-uncased-finetuned-sst-2-english",
    device=-1,  # -1 = CPU; 0 = first GPU.
)

texts = [
    "This LLM API is incredibly fast and easy to use.",
    "The documentation is confusing and the latency is terrible.",
    "The model works fine for most tasks.",
]
results = classifier(texts)
for text, result in zip(texts, results):
    print(f"[{result['label']} | {result['score']:.3f}] {text[:60]}")


# Named entity recognition.
ner = pipeline(
    task="ner",
    model="dbmdz/bert-large-cased-finetuned-conll03-english",
    aggregation_strategy="simple",
    device=-1,
)
text = "Anthropic was founded in San Francisco by Dario Amodei and Daniela Amodei."
entities = ner(text)
for entity in entities:
    print(
        f"{entity['word']!r:25s} -> {entity['entity_group']} "
        f"({entity['score']:.3f})"
    )


# Text generation (small local model).
generator = pipeline(
    task="text-generation",
    model="distilgpt2",
    device=-1,
)
output = generator(
    "The future of AI agents is",
    max_new_tokens=50,
    num_return_sequences=2,
    temperature=0.8,
    do_sample=True,
    pad_token_id=50256,
)
for index, sequence in enumerate(output, start=1):
    generated_text = re.sub(r"\s+", " ", sequence["generated_text"]).strip()
    print(f"Sequence {index}: {generated_text}")


# Summarisation.
# The summarization pipeline was removed in Transformers 5, so use BART
# directly for this sequence-to-sequence task.
summariser_tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
summariser_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")
article = """
Large language models have fundamentally changed how software is built.
Developers now reach for AI APIs as naturally as they reach for database
clients. The shift from rule-based systems to neural language models has
accelerated since the release of GPT-3 in 2020, and the pace has only increased
with instruction-tuned models like ChatGPT, Claude, and Gemini. These models
can write code, explain concepts, extract information, and reason through
complex problems - tasks that previously required specialised rule-based
systems or significant human effort.
"""
inputs = summariser_tokenizer(
    article,
    return_tensors="pt",
    truncation=True,
)
summary_tokens = summariser_model.generate(
    **inputs,
    max_length=60,
    min_length=20,
    do_sample=False,
)
summary = summariser_tokenizer.decode(summary_tokens[0], skip_special_tokens=True)
print(summary)