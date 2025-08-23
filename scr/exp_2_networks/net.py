import os
import csv
import random
from emoatlas import EmoScores
from tqdm import tqdm

# Paths
TOP_OUTPUT_DIR = "../../results/exp2"
PROMPTS_CSV = "../../data/gpt-writing-prompts.csv"
SUBSET_CSV = os.path.join(TOP_OUTPUT_DIR, "1000_stories", "1000_stories.csv")

# Directories
SUBSET_DIR = os.path.dirname(SUBSET_CSV)
GPT_DIR = os.path.join(TOP_OUTPUT_DIR, "gpt")
HUMAN_DIR = os.path.join(TOP_OUTPUT_DIR, "human")

# Ensure directories exist
os.makedirs(SUBSET_DIR, exist_ok=True)
os.makedirs(GPT_DIR, exist_ok=True)
os.makedirs(HUMAN_DIR, exist_ok=True)

# Initialize EmoAtlas
emo = EmoScores(language="english")

# Step 1: Read full prompts dataset and group by prompt
prompt_map = {}
with open(PROMPTS_CSV, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        prm = row['prompt']
        writer = row['writer']
        story = row['story']
        if prm not in prompt_map:
            prompt_map[prm] = {'human': [], 'gpt-3.5': []}
        if writer == 'human':
            prompt_map[prm]['human'].append(story)
        elif writer == 'gpt-3.5':
            prompt_map[prm]['gpt-3.5'].append(story)

# Step 2: Select 1000 prompts that have at least one human and one GPT story
valid_prompts = [p for p, grp in prompt_map.items() if grp['human'] and grp['gpt-3.5']]
if len(valid_prompts) < 1000:
    raise ValueError(f"Not enough valid prompts: found {len(valid_prompts)}, need 1000")
selected = random.sample(valid_prompts, 1000)

# Step 3: Build subset CSV
os.makedirs(os.path.dirname(SUBSET_CSV), exist_ok=True)
with open(SUBSET_CSV, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["prompt", "human", "gpt-3.5"])
    for prm in selected:
        human_story = random.choice(prompt_map[prm]['human'])
        gpt_story = random.choice(prompt_map[prm]['gpt-3.5'])
        writer.writerow([prm, human_story, gpt_story])
print(f"Wrote subset of 1000 human and 1000 GPT stories to {SUBSET_CSV}")

# Step 4: Process subset to build exp_2_networks (filtering out newline tokens)
counts = {'human': 0, 'gpt-3.5': 0}
with open(SUBSET_CSV, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for idx, row in enumerate(tqdm(reader, total=1000), start=1):
        for label in ['human', 'gpt-3.5']:
            story = row[label]
            # Replace literal newline chars before processing
            story_clean = story.replace('\n', ' ').replace('\r', ' ')
            counts[label] += 1
            # generate network from cleaned text
            G = emo.formamentis_network(story_clean)
            # choose output dir
            out_dir = HUMAN_DIR if label == 'human' else GPT_DIR
            filename = f"{label}_pair_{idx}_edges.csv"
            out_path = os.path.join(out_dir, filename)
            # write edge list
            with open(out_path, 'w', newline='', encoding='utf-8') as cf:
                csvw = csv.writer(cf)
                csvw.writerow(["source", "target", "weight"])
                # get edges iterable
                edges = G.edges if isinstance(G.edges, list) else G.edges(data=True)
                for e in edges:
                    # Unpack 2- or 3-tuple
                    if len(e) == 3:
                        u, v, attr = e
                        w = attr.get('weight', 1) if isinstance(attr, dict) else attr
                    elif len(e) == 2:
                        u, v = e
                        w = 1
                    else:
                        continue
                    # Skip placeholder tokens
                    if u.lower() == 'newline' or v.lower() == 'newline':
                        continue
                    # Optionally: skip any non-alphabetic tokens
                    if not (u.isalpha() and v.isalpha()):
                        continue
                    csvw.writerow([u, v, w])
print(f"Processed {counts['human']} human and {counts['gpt-3.5']} GPT stories.")

