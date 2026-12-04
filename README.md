# RMAVD: A Repository-Level Multi-Agent Framework for Software Vulnerability Detection

RMAVD detects vulnerabilities in Python repositories with three agents.

## Agents

| Agent | Role | Model | Input | Output | Description |
|---|---|---|---|---|---|
| **Agent 1: Vulnerability Detector** | Vulnerability detection | `qwen2.5-coder:14b` via Ollama | - Complete file content or file segments<br>- Repository context, including routes, authentication mechanisms, security settings, and helper functions from other files<br>- Pattern/Bandit hints<br>- Repository-level context | - `repo_id`<br>- `file_name`<br>- `line_number`<br>- `cwe`<br>- `vulnerability_class`<br>- `code_snippet`<br>- `evidence`<br>- `source`<br>- `confidence_score`<br>- `origin`<br>- `finding_id`<br>- `evidence_check`<br>- `a1_confidence_raw` | Every file is read whole (complete functions only above 450 lines) with repository context: routes, authentication mechanisms, security settings, helper functions from other files and pattern/Bandit hints; one repository-level pass; a fixed list of 41 classes, each with one CWE; same-family duplicates within 2 lines are merged. Its **evidence tool** checks every finding against the code: a finding without code evidence is kept, marked, and its confidence is lowered to 0.5 |
| **Agent 2: False Positive Reducer** | False-positive reduction | `deepseek-coder-v2:16b` via Ollama | - Source file content<br>- Agent 1 finding details: `finding_id`, `cwe`, `vulnerability_class`, and `line_number`<br>- Agent 1 evidence<br>- Relevant code context: enclosing function when available, or surrounding lines<br>- Evidence-check warning when `evidence_check` is false | - `finding_id`<br>- `decision` (`real` / `false_positive`)<br>- `confidence_score`<br>- `reason` | Sees the whole enclosing function and writes its reason before its decision; for a finding without code evidence it also receives the result of the Agent 1 tool |
| **Agent 3: Judge** | Final decision-making | Rule-based, no LLM | - Agent 1 findings, including their confidence scores and code snippets<br>- Agent 2 reviews, including `finding_id`, `decision`, `confidence_score`, and `reason` | - All Agent 1 finding fields<br>- `decision`<br>- `judge_reason`<br>- `a2_decision`<br>- `a2_confidence`<br>- `a2_reason` | When the agents disagree, the finding is kept only if Agent 1 is more confident than Agent 2. A finding whose reported line is not code (empty, comment, import, lone bracket) is rejected |


**Prompts:** Agent 1 uses two system prompts (a file-level prompt and a repository-level prompt) and Agent 2 uses one system prompt. Each prompt defines the role, task, rules, a structured chain-of-thought and a JSON output format; the file-level prompt of Agent 1 and the prompt of Agent 2 also include few-shot examples. Agent 3 is rule-based and has no prompt.

## Dataset
**RealVuln** 26 intentionally vulnerable Python repositories.
[Github](https://github.com/kolega-ai/Real-Vuln-Benchmark) | [Huggingface](https://huggingface.co/datasets/Kolega-Dev/RealVuln)

**Matching rule:** A prediction is a true positive if it is in the same file, its CWE is one of the acceptable CWEs, and its line is within 10 lines of the labelled location; each label is matched once.

## Repository contents

| File or folder | Description |
|---|---|
| `RMAVD.ipynb` | The three agents, Exp1 and Exp2, and the metrics |
| `core.py` | Functions used by the Streamlit application (agents, matching rule, and metrics) |
| `app.py` | Streamlit application. Tab 1: evaluation dashboard. Tab 2: scanner for public GitHub repositories |
| `results/` | Saved results of the experiments |
| `figs/` | Figures and application screenshots |

## Results (25 test repositories)

<table>
  <tr>
    <td><img src="figs/metrics_comparison.png" alt="Metrics"><br><sub>(a) Metrics</sub></td>
    <td><img src="figs/confusion_matrix.png" alt="Confusion matrices"><br><sub>(b) Confusion matrices</sub></td>
  </tr>
  <tr>
    <td><img src="figs/stacked_components.png" alt="Confusion matrix components"><br><sub>(c) Confusion matrix components</sub></td>
    <td><img src="figs/per_repo_f1.png" alt="F1-score per repository"><br><sub>(d) F1-score per repository</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="figs/metrics_radar.png" alt="Radar chart" width="45%"><br><sub>(e) Radar chart</sub></td>
  </tr>
</table>

**Fig. 1.** Exp1 versus Exp2: (a) metrics, (b) confusion matrices, (c) confusion matrix components, (d) F1-score per repository, and (e) radar chart.

## Application

<table>
  <tr>
    <td><img src="figs/screenshot1.png" alt="Agent 1 only: scan progress"><br><sub>(a) Agent 1 only: scan progress</sub></td>
    <td><img src="figs/screenshot2.png" alt="Agent 1 only: findings table"><br><sub>(b) Agent 1 only: findings table</sub></td>
  </tr>
  <tr>
    <td><img src="figs/screenshot3.png" alt="Agent 1 only: details of a selected finding"><br><sub>(c) Agent 1 only: details of a selected finding</sub></td>
    <td><img src="figs/screenshot4.png" alt="Three agents: scan progress"><br><sub>(d) Three agents: scan progress</sub></td>
  </tr>
  <tr>
    <td><img src="figs/screenshot5.png" alt="Three agents: findings table after review"><br><sub>(e) Three agents: findings table after review</sub></td>
    <td><img src="figs/screenshot6.png" alt="Three agents: details of a selected finding"><br><sub>(f) Three agents: details of a selected finding</sub></td>
  </tr>
</table>

**Fig. 2.** Screenshots of the scanning tab of the RMAVD application: Agent 1 only (a)–(c) and all three agents (d)–(f).

## Run on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AmalAljabri/RMAVD/blob/main/RMAVD.ipynb)

1. Click the badge to open `RMAVD.ipynb` in Google Colab.
2. Select a GPU: **Runtime > Change runtime type > T4 GPU**.
3. Run the cells in order. Run Experiment 1, then Experiment 2, and re-run each cell until it shows `25/25 repos done`.

## View the saved results (no re-run)

The `results/` folder already contains `exp1_results.json`, `exp2_results.json` and `exp2_results_final.json`.

- **App:** run `RESULTS_DIR=results streamlit run app.py` (on Windows PowerShell: `$env:RESULTS_DIR="results"; streamlit run app.py`) and open **Data evaluation dashboard**.
- **Notebook:** run Part 1 to Part 3, skip Experiment 1 and Experiment 2, then run Part 5. On Colab, upload the result files to `/content/results/` first.

## Run locally (VS Code)

```bash
git clone https://github.com/AmalAljabri/RMAVD.git && cd RMAVD
pip install streamlit pandas numpy matplotlib requests ollama datasets gitpython bandit jupyter ipykernel
ollama serve   # skip if the Ollama app is already running (use a separate terminal)
ollama pull qwen2.5-coder:14b
ollama pull deepseek-coder-v2:16b
RESULTS_DIR=results streamlit run app.py
```

## Citation

Aljabri, A. and Aljuhani, A., "RMAVD: A Repository-Level Multi-Agent Framework for Software Vulnerability Detection," Taibah University.
