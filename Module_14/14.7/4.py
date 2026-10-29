import time
import os
from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv

load_dotenv()

# Inisialisasi LLM menggunakan OpenRouter dengan Gemini 2.0 Flash Exp
llm = LLM(
    model="openrouter/openrouter/free", # Auto-router model gratisan OpenRouter
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

# 1. Definisikan Agen (Pekerja & Manajer)
researcher = Agent(
    role="AI Research Analyst",
    goal="Riset topik AI secara mendalam.",
    backstory="Peneliti senior yang ahli dalam sistem LLM.",
    llm=llm,
    verbose=False
)

writer = Agent(
    role="Technical Writer",
    goal="Tulis konten teknis yang fokus pada developer.",
    backstory="Penulis teknis dengan pengalaman Python.",
    llm=llm,
    verbose=False
)

editor = Agent(
    role="Content Editor",
    goal="Edit artikel agar akurat dan siap publikasi.",
    backstory="Editor teliti yang meninjau konten teknis AI.",
    llm=llm,
    verbose=False
)

manager = Agent(
    role="AI Content Production Manager",
    goal="Koordinasikan tim untuk memproduksi konten AI berkualitas.",
    backstory="Manajer produksi berpengalaman yang ahli memecah proyek dan memastikan standar kualitas.",
    llm=llm,
    allow_delegation=True,
    verbose=False
)

# 2. Definisikan 3 Tugas Pipeline
task1 = Task(
    description="Riset tentang 'Vector Databases untuk RAG'. Berikan poin-poin kunci.",
    expected_output="Ringkasan poin-poin riset utama.",
    agent=researcher
)

task2 = Task(
    description="Tulis draf artikel teknis 300 kata berdasarkan hasil riset.",
    expected_output="Draf artikel teknis tentang Vector Databases.",
    agent=writer
)

task3 = Task(
    description="Edit dan tinjau artikel untuk kejelasan, tata bahasa, dan keterbacaan.",
    expected_output="Artikel final yang bersih dan siap dipublikasikan.",
    agent=editor
)

# 3. Fungsi Benchmark
def run_benchmark(process_type, manager_agent=None):
    crew_kwargs = {
        "agents": [researcher, writer, editor],
        "tasks": [task1, task2, task3],
        "process": process_type,
        "verbose": False
    }
    if manager_agent:
        crew_kwargs["manager_agent"] = manager_agent
        
    crew = Crew(**crew_kwargs)
    
    start_time = time.time()
    result = crew.kickoff()
    execution_time = time.time() - start_time
    
    return execution_time, result


def assess_quality(result):
    """Score the final output against the same criteria for both processes."""
    output = str(result).lower()
    criteria = {
        "mentions vector databases": "vector database" in output,
        "mentions RAG": "rag" in output,
        "contains technical detail": len(output) >= 500,
        "contains structured content": "#" in output or "\n-" in output,
    }
    passed = sum(criteria.values())
    return passed, len(criteria), criteria


# 4. Eksekusi
if __name__ == "__main__":
    print("Menjalankan Process.sequential...")
    seq_time, seq_result = run_benchmark(Process.sequential)

    print("\nMenjalankan Process.hierarchical...")
    hier_time, hier_result = run_benchmark(Process.hierarchical, manager_agent=manager)

    print("\n" + "="*45)
    print(f"Waktu Eksekusi Sequential   : {seq_time:.2f} detik")
    print(f"Waktu Eksekusi Hierarchical : {hier_time:.2f} detik")
    print("="*45)

    seq_score, total_criteria, seq_checks = assess_quality(seq_result)
    hier_score, _, hier_checks = assess_quality(hier_result)
    print("\n=== PERBANDINGAN KUALITAS OUTPUT ===")
    print(f"Sequential   : {seq_score}/{total_criteria} ({seq_checks})")
    print(f"Hierarchical : {hier_score}/{total_criteria} ({hier_checks})")

    print("\n=== KAPAN DIGUNAKAN ===")
    print(
        "Process.sequential: gunakan untuk alur linear ketika setiap task "
        "bergantung pada hasil task sebelumnya. Lebih sederhana dan biasanya "
        "lebih cepat."
    )
    print(
        "Process.hierarchical: gunakan ketika manager perlu mendelegasikan, "
        "mengkoordinasikan, atau mengatur ulang pekerjaan antar-agent. "
        "Lebih fleksibel, tetapi memiliki overhead koordinasi."
    )