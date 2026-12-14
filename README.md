# Fan Sentiment and Market Efficiency in NBA Prediction Markets

DSAN-5000 final project, Tommy Carpinelli.

A Quarto website testing whether pre-game fan sentiment on X carries information about
NBA game outcomes that Polymarket's prices do not already reflect. The analysis covers
256 games, 9,072 posts from the 24 hours before tip-off, and price snapshots at three
horizons before each game.

The short answer is that Polymarket's NBA markets are well calibrated, fan-favoured
teams slightly beat their price rather than falling short of it, and no forecast built
on the sentiment measure beats the raw market price out of sample.

Repository: <https://github.com/tnelli4/project>
Deployed by `build.sh` to Georgetown Domains at `public_html/dsan-5000-finalproj/`.

## Layout

| Path | Contents |
|---|---|
| `index.qmd` | Landing page: research questions, data overview, literature review |
| `report/report.qmd` | The report, written for a non-technical reader |
| `report/figures/` | Figures for the report, built by `code/report_figures.py` |
| `technical-details/*/main.ipynb` | Collection, cleaning, EDA, unsupervised, supervised |
| `technical-details/progress-log.qmd` | Session by session progress |
| `technical-details/llm-usage-log.qmd` | How LLM tools were used, and the classifier prompt |
| `code/` | Scripts the notebooks import or that were run once |
| `assets/` | Bibliography, CSL style, favicon |
| `data/` | Raw and processed data, not committed |

## Building the site

```
quarto render          # writes _site/
./build.sh             # renders, fixes permissions, then prompts to push and deploy
```

Notebooks render from their stored outputs. `execute: enabled: false` in `_quarto.yml`
keeps Quarto from re-running them, which matters most for the data-collection notebook:
re-executing it calls a paid API and rebuilds the game sample. It has broken the raw
data once already, which is what `code/recover_game_universe.py` exists to undo.

## Running the code

Python 3.12. From the repository root:

```
python code/stance_classifier.py validate    # score the prompt on the hand labels
python code/stance_classifier.py classify    # batch-classify every collected post
python code/draw_validation_sample.py        # draw a blind 50-post validation sample
python code/score_validation_sample.py       # score it once LABEL is filled in
python code/report_figures.py                # rebuild report/figures/
python code/recover_game_universe.py         # repair the raw game universe if re-run
```

`code/spec_curve.py` is a module rather than a script. It holds the specification curve
machinery and is imported by the supervised-learning notebook.

## Dependencies

```
pandas numpy scipy scikit-learn statsmodels matplotlib seaborn
sentence-transformers anthropic pydantic jupyter
```

Quarto itself is installed separately, from <https://quarto.org>.

`sentence-transformers` is only needed for the unsupervised page, which caches its
embeddings to `data/processed-data/post_embeddings.npy` and loads them from there if the
file exists. `anthropic` is only needed to re-run the stance classifier.

## API keys

Two are needed, and only if you are re-collecting or re-classifying:

* `ANTHROPIC_API_KEY`, read from the environment or from `keys.env`, for the stance
  classifier.
* `X_BEARER_TOKEN`, read from the environment or from `~/.x_token`, for the post
  collection. Without it the collection cells skip themselves.

Polymarket needs no key.

## Data

`data/raw-data/` and `data/processed-data/` are gitignored and not part of the
repository. The raw collection cost $45.36 in X API spend and cannot be re-fetched
identically, since the full-archive search is not guaranteed to return the same posts
twice. The paid collection sits behind a `COLLECT = False` flag and a hard spend cap.

The data-collection notebook documents every source, endpoint and sampling rule, and
the data-cleaning notebook documents how the raw files become `posts_clean.csv` and
`games_clean.csv`, which everything downstream reads.
