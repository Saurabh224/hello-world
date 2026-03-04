# hello-world

## Karpathy ML Twitter Agent

This repo includes a small Python agent that downloads Andrej Karpathy's Twitter posts (via RSS mirror) and shows only machine-learning-related posts.

### Run

```bash
python3 karpathy_ml_agent.py --limit 5
```

### Options

- `--url`: custom RSS feed URL (default: `https://nitter.net/karpathy/rss`)
- `--limit`: number of filtered posts to print
- `--keyword`: add extra ML keywords (use multiple times)

Example:

```bash
python3 karpathy_ml_agent.py --limit 3 --keyword vision --keyword robotics
```

### Test

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```
