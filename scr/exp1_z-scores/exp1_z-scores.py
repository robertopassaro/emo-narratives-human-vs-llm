import nltk
import pandas as pd
from emoatlas import EmoScores
from tqdm import tqdm
import sys

# Ensure NLTK WordNet data is available
nltk.download('wordnet')


# Helper to read stories (one per blank-line separated block)
def read_stories(path):
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()
    return [chunk.strip() for chunk in raw.split("\n\n") if chunk.strip()]


# Load stories into lists
human_texts = read_stories("../../data/human_stories.txt")
gpt_texts = read_stories("../../data/gpt-3.5_stories.txt")
print(f"Loaded {len(human_texts)} human stories and {len(gpt_texts)} GPT-3.5 stories")


# Initialize EmoAtlas once
emo = EmoScores(language="english")


# Compute z-scores for human stories
print("Computing z-scores for human stories...", flush=True)
human_zscores = []
for text in tqdm(human_texts, desc="Human stories", unit="story", file=sys.stdout):
    z = emo.zscores(text)
    z['writer'] = 'human'
    human_zscores.append(z)


# Compute z-scores for GPT-3.5 stories
print("Computing z-scores for GPT-3.5 stories...", flush=True)
gpt_zscores = []
for text in tqdm(gpt_texts, desc="GPT-3.5 stories", unit="story", file=sys.stdout):
    z = emo.zscores(text)
    z['writer'] = 'gpt-3.5'
    gpt_zscores.append(z)


# Combine analysis and save
df = pd.DataFrame(human_zscores + gpt_zscores)
df.to_csv("../../exp1/per_story_z-scores.csv", index=False)
print("Per-story z-scores saved to per_story_z-scores.csv")
