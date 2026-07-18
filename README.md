# UCL Knockout Bracket Predictor

A machine learning model that predicts UEFA Champions League knockout-stage bracket outcomes (Round of 16 → Final), using a dynamic Elo rating system, data-derived league strength weights, rolling form, historical European performance, and season standing — fed into an XGBoost classifier that simulates the full bracket round by round.

## Problem

Given a knockout bracket of matchups for a given season, predict the winner of every tie, round by round, through to the final — using only information that would genuinely have been available before that round was played (no lookahead).

## Approach

### League strength weights — derived from data, not assigned by hand
Rather than manually assigning prestige scores to leagues or clubs, each country's strength weight is computed directly from actual results in European competition (Champions League / Europa League): a country whose clubs perform better in continental play earns a higher weight. This weight later scales how much a single match result should move a team's rating — a strong result in a stronger league carries more signal than the same result elsewhere.

### Dynamic Elo rating system
Every team carries a rolling Elo rating updated match-by-match through the full historical dataset. Only the **pre-match** rating is used as a feature — never the post-match rating — since using post-match information would leak the outcome being predicted. The rating update (K-factor) is adjusted by two "ingenuity" factors:
- **Margin of victory**: a logarithmic (not linear) function of goal difference — winning 5-0 matters more than 1-0, but not five times more
- **League strength**: results in stronger leagues move ratings more than the same result in weaker ones

### Additional features
- **Rolling form**: mean goal difference over each team's last 5 matches
- **"Euro DNA"**: expanding historical win rate specifically in Champions League matches — captures a team's track record in this exact competition, separate from general league form
- **Season points-per-game**: expanding mean of league points within the current season
- All rolling/expanding features are shifted by one match before use, so no feature for a given match ever includes information from that match itself

### Model
XGBoost classifier (`n_estimators=200, max_depth=3, learning_rate=0.05`) trained on matches strictly before **June 2017**, evaluated on brackets from later seasons — a genuine temporal train/test split rather than a random one.

### Bracket simulation
Predictions cascade through the bracket: Round of 16 winners are resolved into Quarter Final matchups, Quarter Final winners into Semi Finals, and so on to the Final — each round's placeholders (e.g. "Winner of QF1") are dynamically resolved as earlier rounds complete, rather than treating each match as an independent, isolated prediction.

## Results

- **Public leaderboard score: 34.375**
- **Private leaderboard score: 47.76785**

## Repository Structure

```
ucl-bracket-predictor/
├── README.md
├── requirements.txt
├── .gitignore
└── predict_bracket.py
```

## Data

Training data was a historical European football match dataset (`Full_Dataset.csv`) spanning multiple domestic leagues and European competitions (2002–2022 seasons), plus bracket structure files (`train.json`, `test_matchups.json`) defining each season's knockout matchups. **Raw data files are not included in this repository** — team-level match data of this kind is typically sourced under terms that restrict redistribution.

To reproduce this pipeline, you would need an equivalent dataset with match-level columns for team, opponent, scores, competition, country, season, and date, plus bracket matchup files in the JSON structure referenced in `predict_bracket.py`.

## Repository Structure & Usage

```bash
pip install -r requirements.txt
python predict_bracket.py
```

Expects `Full_Dataset.csv` and `test_matchups.json` in the working directory; outputs `submission.csv`.

## Tech Stack

- pandas, NumPy
- XGBoost

## Future Improvements

- Formal cross-validation across multiple season-based splits rather than a single train/test cutoff, to get a more robust generalization estimate
- Incorporate squad-level features (market value, injuries, head-to-head history) beyond aggregate team stats
- Tune Elo K-factor and rolling-window sizes systematically rather than by fixed defaults

## License

MIT
