"""Benchmark two HuggingFace text-generation pipelines."""

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from transformers import pipeline


@dataclass
class BenchmarkResult:
    prompt_number: int
    prompt: str
    latency_seconds: float
    output_length: int


class ModelBenchmark:
    def __init__(
        self,
        first_model: str = "distilgpt2",
        second_model: str = "gpt2",
        device: int = -1,
    ) -> None:
        self.model_names = (first_model, second_model)
        self.pipelines = {
            model_name: pipeline(
                task="text-generation",
                model=model_name,
                device=device,
            )
            for model_name in self.model_names
        }

    def run(
        self,
        prompts: list[str],
        max_new_tokens: int = 30,
    ) -> dict[str, list[BenchmarkResult]]:
        if len(prompts) != 10:
            raise ValueError("ModelBenchmark requires exactly 10 prompts.")

        results: dict[str, list[BenchmarkResult]] = {}
        for model_name, generator in self.pipelines.items():
            model_results = []
            for prompt_number, prompt in enumerate(prompts, start=1):
                started_at = perf_counter()
                output: list[dict[str, Any]] = generator(
                    prompt,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=generator.tokenizer.eos_token_id,
                )
                latency_seconds = perf_counter() - started_at
                generated_text = output[0]["generated_text"]
                model_results.append(
                    BenchmarkResult(
                        prompt_number=prompt_number,
                        prompt=prompt,
                        latency_seconds=latency_seconds,
                        output_length=len(generated_text),
                    )
                )
            results[model_name] = model_results
        return results

    def print_comparison(
        self,
        results: dict[str, list[BenchmarkResult]],
    ) -> None:
        first_model, second_model = self.model_names
        first_results = results[first_model]
        second_results = results[second_model]
        header = (
            f"{'#':>2}  {'Prompt':<38} "
            f"{first_model + ' latency':>18} {first_model + ' chars':>15} "
            f"{second_model + ' latency':>18} {second_model + ' chars':>15}"
        )
        print(header)
        print("-" * len(header))
        for first, second in zip(first_results, second_results):
            prompt = first.prompt
            if len(prompt) > 35:
                prompt = prompt[:32] + "..."
            print(
                f"{first.prompt_number:>2}  {prompt:<38} "
                f"{first.latency_seconds:>15.3f}s {first.output_length:>15} "
                f"{second.latency_seconds:>15.3f}s {second.output_length:>15}"
            )

        print("\nAverages")
        for model_name in self.model_names:
            model_results = results[model_name]
            average_latency = sum(
                result.latency_seconds for result in model_results
            ) / len(model_results)
            average_length = sum(
                result.output_length for result in model_results
            ) / len(model_results)
            print(
                f"{model_name}: {average_latency:.3f}s latency, "
                f"{average_length:.1f} output characters"
            )


if __name__ == "__main__":
    prompts = [
        "Explain retrieval-augmented generation in one sentence.",
        "What is a vector database?",
        "Describe how a neural network learns.",
        "Give three benefits of local language models.",
        "Explain the difference between training and inference.",
        "What is the purpose of tokenization?",
        "Describe a practical use of embeddings.",
        "Why is prompt engineering useful?",
        "Explain what fine-tuning changes in a model.",
        "Give a short definition of artificial intelligence.",
    ]

    benchmark = ModelBenchmark()
    benchmark.print_comparison(benchmark.run(prompts))