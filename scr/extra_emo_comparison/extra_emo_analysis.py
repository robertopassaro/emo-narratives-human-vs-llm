import nltk
import pandas as pd
from emoatlas import EmoScores
from tqdm import tqdm

from scr.extra_emo_comparison.extra_stats import c

# 1) Ensure NLTK WordNet data is available
nltk.download('wordnet')


# 2) Helper to read stories (one per blank-line separated block)
def read_stories(path):
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()
    return [chunk.strip() for chunk in raw.split("\n\n") if chunk.strip()]


# 3) Load stories into lists
human_texts = read_stories("../../data/human_stories.txt")
gpt_texts   = read_stories("../../data/gpt-3.5_stories.txt")
print(f"Loaded {len(human_texts)} human stories and {len(gpt_texts)} GPT-3.5 stories")


# 4) Initialize EmoAtlas once
emo = EmoScores(language="english")


# 5) Process human stories with progress bar
print("Processing human stories...")
human_emotions = []
for text in tqdm(human_texts, desc="Human stories", unit="story"):
    scores = c
    scores['writer'] = 'human'
    human_emotions.append(scores)


# 6) Process GPT-3.5 stories with progress bar
print("Processing GPT-3.5 stories...")
gpt_emotions = []
for text in tqdm(gpt_texts, desc="GPT-3.5 stories", unit="story"):
    scores = emo.emotions(text)
    scores['writer'] = 'gpt-3.5'
    gpt_emotions.append(scores)


# 7) Combine analysis and save
results_df = pd.DataFrame(human_emotions + gpt_emotions)
results_df.to_csv("../../extra/per_story_emotions.csv", index=False)
print("Per-story emotions saved to per_story_emotions.csv")