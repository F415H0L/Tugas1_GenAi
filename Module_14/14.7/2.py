"""Code review crew with developer, security, performance, and lead agents."""

import os

from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
if not api_key:
    raise RuntimeError("ANTHROPIC_API_KEY is not set in the .env file.")

llm = LLM(
    model="openai/qwen/qwen3.8-max:free",
    api_key=api_key,
    base_url="https://api.xkiro.com/v1",
)

developer = Agent(
    role="Developer",
    goal="Understand and improve the submitted Python code.",
    backstory="A careful Python developer who writes clear, maintainable code.",
    llm=llm,
    allow_delegation=False,
    verbose=False,
)

security_reviewer = Agent(
    role="Security Reviewer",
    goal="Find vulnerabilities and explain precise security fixes.",
    backstory=(
        "An application security specialist who checks untrusted input, "
        "injection risks, secrets, and unsafe execution."
    ),
    llm=llm,
    allow_delegation=False,
    verbose=False,
)

performance_reviewer = Agent(
    role="Performance Reviewer",
    goal="Find inefficiencies and recommend measurable optimizations.",
    backstory=(
        "A performance engineer who analyzes complexity, repeated work, "
        "memory usage, and scalability."
    ),
    llm=llm,
    allow_delegation=False,
    verbose=False,
)

lead = Agent(
    role="Lead Reviewer",
    goal="Merge all review feedback into a prioritized final report.",
    backstory=(
        "A senior engineer who resolves conflicting feedback and produces "
        "clear, actionable code review reports."
    ),
    llm=llm,
    allow_delegation=False,
    verbose=False,
)

snippet = """\
def get_user_profile(user_id, users):
    query = "SELECT * FROM users WHERE id = '" + user_id + "'"
    rows = db.execute(query).fetchall()
    profile = {}
    for row in rows:
        profile[row[0]] = row
    for _ in range(len(users)):
        for key in profile:
            if key == user_id:
                return profile[key]
    return None
"""

developer_task = Task(
    description=f"""Review the following Python snippet and describe what it
does, then propose a corrected implementation.

```python
{snippet}
```""",
    expected_output="A concise code explanation and corrected Python version.",
    agent=developer,
)

security_task = Task(
    description=f"""Perform a security review of this Python snippet:

```python
{snippet}
```

Identify each vulnerability, its impact, and a specific remediation. Do not
assume that input is trusted.""",
    expected_output="A prioritized security findings report.",
    agent=security_reviewer,
)

performance_task = Task(
    description=f"""Perform a performance review of this Python snippet:

```python
{snippet}
```

Analyze time complexity, unnecessary work, database access, and memory use.
Give concrete optimization recommendations.""",
    expected_output="A performance findings report with complexity analysis.",
    agent=performance_reviewer,
)

lead_task = Task(
    description="""Merge the developer, security, and performance reviews into
one final code review report. Rank findings by severity and include:
1. Executive summary
2. Security findings
3. Performance findings
4. Recommended corrected code
5. Final verdict""",
    expected_output="A structured, actionable Markdown code review report.",
    agent=lead,
    context=[developer_task, security_task, performance_task],
)

crew = Crew(
    agents=[developer, security_reviewer, performance_reviewer, lead],
    tasks=[developer_task, security_task, performance_task, lead_task],
    process=Process.sequential,
    verbose=False,
    memory=False,
)

result = crew.kickoff()
print("=== FINAL CODE REVIEW ===")
print(str(result).encode("ascii", errors="replace").decode("ascii"))