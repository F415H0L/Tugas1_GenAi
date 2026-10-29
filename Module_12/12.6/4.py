"""LoRA fine-tuning and inference verification on 20 Python Q&A pairs."""

import re
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


MODEL_NAME = "distilgpt2"
OUTPUT_DIR = Path(__file__).with_name("python_lora_output")
ADAPTER_DIR = Path(__file__).with_name("python_lora_adapter")

QA_PAIRS = [
    ("What keyword defines a function in Python?", "def"),
    ("What keyword creates a class in Python?", "class"),
    ("What data type stores an ordered collection that can change?", "list"),
    ("What data type stores unique values?", "set"),
    ("What data type stores key-value pairs?", "dictionary"),
    ("What symbol starts a comment in Python?", "#"),
    ("What function displays text in Python?", "print"),
    ("What function returns the number of items?", "len"),
    ("What keyword exits a loop early?", "break"),
    ("What keyword skips to the next loop iteration?", "continue"),
    ("What keyword handles exceptions?", "try"),
    ("What keyword catches an exception?", "except"),
    ("What keyword imports a module?", "import"),
    ("What value represents the absence of a value?", "None"),
    ("What operator tests equality?", "=="),
    ("What operator assigns a value?", "="),
    ("What function creates a sequence of integers?", "range"),
    ("What keyword returns a value from a function?", "return"),
    ("What type represents true or false?", "bool"),
    ("What method adds an item to the end of a list?", "append"),
]


def build_dataset(tokenizer: AutoTokenizer) -> Dataset:
    examples = [
        f"Question: {question}\nAnswer: {answer}"
        for question, answer in QA_PAIRS
    ]
    dataset = Dataset.from_dict({"text": examples * 3})

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=64,
            padding="max_length",
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    return tokenized.map(
        lambda batch: {"labels": batch["input_ids"]},
        batched=True,
    )


def train_adapter(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
) -> None:
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=32,
        target_modules=["c_attn"],
        lora_dropout=0.05,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=30,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=5e-4,
        fp16=False,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=build_dataset(tokenizer),
    )
    trainer.train()
    peft_model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def verify_adapter(tokenizer: AutoTokenizer) -> int:
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
    model.eval()
    correct = 0

    for question, expected_answer in QA_PAIRS:
        prompt = f"Question: {question}\nAnswer:"
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).split("\n", 1)[0].strip()
        is_correct = normalise(expected_answer) in normalise(answer)
        correct += int(is_correct)
        status = "PASS" if is_correct else "FAIL"
        print(f"[{status}] {question} -> {answer}")

    print(f"\nVerification: {correct}/{len(QA_PAIRS)} answers matched.")
    return correct


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    train_adapter(tokenizer, base_model)
    matched = verify_adapter(tokenizer)
    if matched != len(QA_PAIRS):
        raise RuntimeError(
            f"Fine-tuned model verification failed: {matched}/{len(QA_PAIRS)}."
        )