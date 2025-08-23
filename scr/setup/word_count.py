def read_stories(path):
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()
    # Stories are separated by double newlines
    return [chunk.strip() for chunk in raw.split("\n\n") if chunk.strip()]

# Load human and GPT stories
human_stories = read_stories("../../data/human_stories.txt")
gpt_stories = read_stories("../../data/gpt-3.5_stories.txt")

# Count words per story (split on whitespace)
human_word_counts = [len(story.split()) for story in human_stories]
gpt_word_counts = [len(story.split()) for story in gpt_stories]

# Compute stats
results = {
    "human": {
        "num_stories": len(human_word_counts),
        "total_words": sum(human_word_counts),
        "mean_words": sum(human_word_counts) / len(human_word_counts) if human_word_counts else 0,
    },
    "gpt-3.5": {
        "num_stories": len(gpt_word_counts),
        "total_words": sum(gpt_word_counts),
        "mean_words": sum(gpt_word_counts) / len(gpt_word_counts) if gpt_word_counts else 0,
    },
}

# Print analysis
for group, stats in results.items():
    print(f"{group}:")
    print(f"  Number of stories: {stats['num_stories']}")
    print(f"  Total words: {stats['total_words']}")
    print(f"  Mean words per story: {stats['mean_words']:.2f}")
