import pandas as pd

# 1) Load your CSV
df = pd.read_csv("../../data/gpt-writing-prompts.csv")

# 2) Drop rows where story is missing entirely
df = df.dropna(subset=["story"])

# 3) Ensure story is treated as text
df["story"] = df["story"].astype(str)

# 4) Split by writer
human_texts = df.loc[df.writer == "human", "story"].tolist()
gpt_texts = df.loc[df.writer == "gpt-3.5", "story"].tolist()

# 5) Write out
with open("../../data/human_stories.txt", "w", encoding="utf-8") as f:
    for s in human_texts:
        f.write(s.strip() + "\n\n")

with open("../../data/gpt-3.5_stories.txt", "w", encoding="utf-8") as f:
    for s in gpt_texts:
        f.write(s.strip() + "\n\n")

print(f"Wrote {len(human_texts)} human stories → human_stories.txt")
print(f"Wrote {len(gpt_texts)} GPT-3.5 stories → gpt-3.5_stories.txt")