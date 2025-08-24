# Emo-Narratives: Human vs GPT-3.5

## Overview
This repository compares emotional expression and conceptual structure in short stories authored by humans versus GPT-3.5. We extract Plutchik’s emotions with **EmoAtlas** and construct **textual forma mentis networks (TFMNs)** in which nodes are lemmatized concepts and edges encode syntactic/semantic associations. The analyses evaluate group differences in affect (z-scores against a neutral baseline) and network topology (clustering, path length, community structure).

## Repository Structure

    scr/                    # Analysis scripts
    results/                # Generated outputs (plots, CSVs, GraphML) — tracked via Git LFS
    data/                   # Raw dataset (download separately; ignored by Git)

## Installation

    git clone git@github.com:robertopassaro/emo-narratives-human-vs-llm.git
    cd emo-narratives-human-vs-llm
    pip install -r requirements.txt

> Note: Large artifacts in `results/` use **Git LFS**. Collaborators should install Git LFS before cloning or run:
>
>     git lfs install
>     git lfs pull

## Dataset
To reproduce the analyses, download **GPT-WritingPrompts** from Hugging Face and place it under `data/`:

- https://huggingface.co/datasets/vkpriya/GPT-WritingPrompts

## Usage
1. Prepare the dataset under `data/` as above.
2. Run the analysis scripts in `scr/` to compute emotion scores and build networks.
3. Outputs (CSV, GraphML, plots) are written under `results/`.

Because entry points vary by script, consult inline docstrings and per-script `argparse` help (e.g., `python <script>.py -h`) within `scr/`. The repository is organized so that Experiment 1 (full dataset) and Experiment 2 (prompt-matched subset) can be executed with corresponding scripts in `scr/`.

## Findings
Our analyses reveal systematic emotional and structural differences between human- and GPT-3.5-authored narratives:

- **Emotional profiles**: GPT-3.5 consistently shows a positivity bias, with elevated joy, trust, anticipation, and surprise, while under-expressing anger, disgust, fear, and sadness. Humans display a more balanced emotional distribution, with stronger enrichment in negative emotions when measured against a neutral baseline.

- **Lexical patterns**: GPT-3.5 tends to use a higher volume of frequent, prototypical emotional tokens. Human authors employ fewer such tokens, but in ways that deviate more strongly from baseline expectations, suggesting more distinctive usage of negative affect.

- **Semantic networks**: Aggregated TFMNs from human narratives exhibit higher clustering and modularity, indicating denser local associations and more pronounced community structure. GPT-3.5 networks are more uniform and less clustered, though both groups show comparable global navigability (average shortest path length).

Together, these findings highlight stylistic differences: GPT-3.5 outputs are lexically abundant and positively valenced, whereas human texts cultivate richer negative affect and more locally cohesive conceptual structures.

## References and Tools
- EmoAtlas (emotions & TFMNs): https://github.com/massimostel/emoatlas

## License
This project is licensed under the [MIT License](./LICENSE).
