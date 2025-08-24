# 📘 Emo-Narratives: Human vs GPT-3.5

---

## 🔍 Overview
This project combines **affective computing** and **cognitive network science** to compare **human-authored** and **GPT-3.5-generated** short stories.  
We extract **Plutchik’s emotions** using [**EmoAtlas**](https://doi.org/10.3758/s13428-024-02240-5) and construct **textual forma mentis networks (TFMNs)**, where nodes are lemmatized concepts and edges capture syntactic/semantic associations.  

Key insights:
- GPT-3.5 narratives show a strong **positivity bias** (joy, trust, anticipation, surprise).  
- Human narratives display more balanced and **richer negative affect** (anger, disgust, fear, sadness).  
- Human conceptual networks exhibit **higher clustering** and **modularity**, while GPT-3.5 networks are more **uniform** but less clustered.

---

## 🗂 Repository Structure
\`\`\`
scr/                   # Core analysis code
  exp_1_networks/      # Scripts for Experiment 1 (full dataset)
  exp_2_networks/      # Scripts for Experiment 2 (1,000 prompt-matched pairs)
results/               # Generated outputs (plots, CSVs, GraphML) [LFS-tracked]
data/                  # Raw dataset (must be downloaded separately)
\`\`\`

---

## ⚙️ Installation
Clone the repository and install dependencies:

\`\`\`bash
git clone git@github.com:robertopassaro/emo-narratives-human-vs-llm.git
cd emo-narratives-human-vs-llm
pip install -r requirements.txt
\`\`\`

Python ≥ 3.10 recommended.

---

## 📥 Dataset
To replicate the analyses, you need to download the **GPT-WritingPrompts** dataset from Hugging Face:

👉 [https://huggingface.co/datasets/vkpriya/GPT-WritingPrompts](https://huggingface.co/datasets/vkpriya/GPT-WritingPrompts)

After download, place the files inside the project’s \`data/\` folder:

\`\`\`
data/
  human/...
  gpt/...
\`\`\`

---

## 🚀 Usage
### Workflow summary

| Step | Script(s)                   | Input                          | Output                          |
|------|-----------------------------|--------------------------------|---------------------------------|
| 1    | \`scr/exp_1_networks/*.py\`   | Human + GPT stories (\`data/\`)  | Emotion z-scores (\`results/exp1/\`) |
| 2    | \`scr/exp_2_networks/*.py\`   | Matched subset of 1,000 pairs  | Aggregated TFMNs, metrics (\`results/exp2/\`) |
| 3    | Analysis notebooks          | Processed CSVs + GraphML       | Plots, statistical summaries    |

**Example** (Experiment 1):
\`\`\`bash
python scr/exp_1_networks/run_analysis.py --input data/human/ --output results/exp1/
\`\`\`

---

## 📊 Results
- GPT-3.5 → more **positive affect** and frequent prototypical emotion words.  
- Humans → more **balanced emotional expression** and **locally cohesive semantic networks**.  
- Full statistical outputs and plots are stored under [\`results/\`](./results).  

---

## 📄 License
This project is licensed under the [MIT License](./LICENSE).
cat > LICENSE << 'EOF'
MIT License

Copyright (c) 2025 Roberto Passaro

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
