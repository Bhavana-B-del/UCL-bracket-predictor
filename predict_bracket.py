"""
UCL Knockout Bracket Predictor
================================
Predicts UEFA Champions League knockout-stage outcomes (Round of 16 -> Final)
using a dynamic Elo rating system, data-derived league strength weights, rolling
form, historical European performance, and season points-per-game, fed into an
XGBoost classifier. Simulates full brackets round-by-round, resolving
"Winner of X vs Y" placeholders as each round completes.
"""

import re
import json

import numpy as np
import pandas as pd
import xgboost as xgb


# ============================================================
# 1. DATA LOADING & CLEANING
# ============================================================

def load_and_clean_data(path):
    """Load the raw match dataset and drop columns/rows not needed for modelling."""
    df = pd.read_csv(path)
    df.drop(
        ['Home_Score_AET', 'Away_Score_AET', 'Home_Penalties', 'Away_Penalties'],
        axis=1, inplace=True
    )
    df.dropna(
        subset=['Team_Score', 'Opponent_Score', 'Team_Points', 'Opponent_Points'],
        how='all', axis=0, inplace=True
    )
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    return df


def normalize_team_names(df):
    """Standardize team name variants across data sources (abbreviations,
    alternate spellings, accented characters) so the same club is never
    treated as two different entities."""
    name_mapping_1 = {
        "MANCHESTER UTD": "MANCHESTER UNITED",
        "TOTTENHAM": "TOTTENHAM HOTSPUR",
        "PARIS SAINT GERMAIN": "PARIS SAINT-GERMAIN",
        "PSV": "PSV EINDHOVEN", "FC PORTO": "PORTO", "FC SCHALKE 04": "SCHALKE 04",
        "INTER": "INTER MILAN",
    }
    df['Team'] = df['Team'].replace(name_mapping_1).apply(lambda x: x.title())
    df['Opponent'] = df['Opponent'].replace(name_mapping_1).apply(lambda x: x.title())

    name_mapping_2 = {
        'Sporting Cp': 'Sporting CP', 'Rb Leipzig': 'RB Leipzig', 'Ac Milan': 'AC Milan',
        'Psv Eindhoven': 'PSV Eindhoven', 'Olympiacos Piraeus': 'Olympiacos',
        'Fenerbahce': 'Fenerbahçe', 'Cska Moscow': 'CSKA Moscow',
        'Inter Milan': 'Internazionale', 'Stuttgarter Kickers': 'Stuttgart',
    }
    df['Team'] = df['Team'].replace(name_mapping_2)
    df['Opponent'] = df['Opponent'].replace(name_mapping_2)
    return df


# ============================================================
# 2. LEAGUE STRENGTH WEIGHTS (data-derived, not hand-assigned)
# ============================================================

def get_league_weights(df):
    """Derive a per-country strength weight from actual European competition
    results, rather than hand-assigning prestige scores. A country's teams
    that perform better in continental competition get a higher weight,
    which later scales the Elo K-factor for matches involving that league."""
    euro_comps = ['uefa-champions-league', 'uefa-europa-league']
    domestic_comps = ['primera-division', 'premier-league', 'bundesliga',
                       'ligue-1', 'serie-a', 'fa-cup']

    domestic_df = df[df['Competition'].isin(domestic_comps)]
    team_to_country = domestic_df.groupby('Team')['Country'].first().to_dict()

    euro_df = df[df['Competition'].isin(euro_comps)].copy()
    euro_df['Team_Country'] = euro_df['Team'].map(team_to_country)

    def win_value(row):
        if row['Team_Score'] > row['Opponent_Score']:
            return 1.0
        if row['Team_Score'] == row['Opponent_Score']:
            return 0.5
        return 0.0

    euro_df['Win_Value'] = euro_df.apply(win_value, axis=1)
    return euro_df.groupby('Team_Country')['Win_Value'].mean().to_dict()


def apply_league_weights(df, league_weights):
    """Attach the league-strength weight to every row, with European
    competitions themselves weighted highest since they represent the top
    competitive tier."""
    df['League_Weight'] = df['Country'].map(league_weights)
    df.loc[df['Competition'] == 'uefa-champions-league', 'League_Weight'] = 2.0
    df.loc[df['Competition'] == 'uefa-europa-league', 'League_Weight'] = 1.5
    df['League_Weight'] = df['League_Weight'].fillna(1.0)
    df.loc[df['League_Weight'] <= 0, 'League_Weight'] = 0.5  # safety floor
    return df


# ============================================================
# 3. DYNAMIC ELO RATING SYSTEM
# ============================================================

def calculate_dynamic_elo(df, base_k=20, start_rating=1500):
    """Compute a rolling Elo rating for every team across match history.
    Only the PRE-match rating is stored as a feature, to avoid leaking the
    match's own outcome into its own input.

    The K-factor (how much a single result moves a team's rating) scales
    with both goal margin (bigger wins move the needle more, but
    logarithmically rather than linearly) and league strength (a big win in
    a stronger league is more informative than the same result elsewhere).
    """
    df = df.sort_values(by='Date').reset_index(drop=True)
    team_ratings = {}
    elo_team_col, elo_opp_col = [], []

    for _, row in df.iterrows():
        team, opp = row['Team'], row['Opponent']
        r_team = team_ratings.get(team, start_rating)
        r_opp = team_ratings.get(opp, start_rating)
        elo_team_col.append(r_team)
        elo_opp_col.append(r_opp)

        if row['Team_Score'] > row['Opponent_Score']:
            actual_score = 1.0
        elif row['Team_Score'] == row['Opponent_Score']:
            actual_score = 0.5
        else:
            actual_score = 0.0

        expected_score = 1 / (1 + 10 ** ((r_opp - r_team) / 400))

        goal_diff = abs(row['Team_Score'] - row['Opponent_Score'])
        margin_mult = np.log(goal_diff + 1) + 1 if goal_diff > 0 else 1
        league_mult = row.get('League_Weight', 1.0)
        k_factor = base_k * margin_mult * league_mult

        rating_change = k_factor * (actual_score - expected_score)
        team_ratings[team] = r_team + rating_change
        team_ratings[opp] = r_opp - rating_change  # zero-sum update

    df['Team_Elo'] = elo_team_col
    df['Opponent_Elo'] = elo_opp_col
    df['Elo_Diff'] = df['Team_Elo'] - df['Opponent_Elo']
    return df


# ============================================================
# 4. FEATURE ENGINEERING (form, European pedigree, season standing)
# ============================================================

def build_features(df):
    """Build the remaining model features: rolling recent form, historical
    European ('DNA') win rate, and season points-per-game — all computed as
    expanding/rolling windows shifted by one match, so no feature ever
    includes the match it's predicting."""
    df['Date'] = pd.to_datetime(df['Date'])
    numeric_cols = ['Team_Score', 'Opponent_Score', 'Team_Elo', 'Opponent_Elo', 'League_Weight']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(np.float32)

    df = df.sort_values(['Team', 'Date']).reset_index(drop=True)
    df['Is_Win'] = (df['Team_Score'] > df['Opponent_Score']).astype(np.int8)

    # Rolling recent form: mean goal difference over the last 5 matches
    df['GD'] = (df['Team_Score'] - df['Opponent_Score']).astype(np.float32)
    df['Rolling_GD_5'] = (
        df.groupby('Team')['GD']
        .transform(lambda x: x.rolling(5, min_periods=1).mean().shift(1))
        .fillna(0).astype(np.float32)
    )

    # "Euro DNA": expanding historical win rate in the Champions League specifically
    ucl_mask = df['Competition'].str.contains('champions-league', case=False, na=False)
    df['Euro_DNA'] = 0.2  # default for teams with no UCL history
    df.loc[ucl_mask, 'Euro_DNA'] = (
        df[ucl_mask].groupby('Team')['Is_Win']
        .transform(lambda x: x.expanding().mean().shift(1)).fillna(0.2)
    )
    df['Euro_DNA'] = df.groupby('Team')['Euro_DNA'].ffill().astype(np.float32)

    # Season points-per-game (expanding mean within season)
    df['pts'] = np.where(
        df['Is_Win'] == 1, 3, np.where(df['Team_Score'] == df['Opponent_Score'], 1, 0)
    ).astype(np.int8)
    df['Season_PPG'] = (
        df.groupby(['season', 'Team'])['pts']
        .transform(lambda x: x.expanding().mean().shift(1)).fillna(1.0).astype(np.float32)
    )

    # Mirror opponent's own feature values onto each row so relative
    # ("Diff") features can be computed without a full self-join
    cols_to_mirror = ['Date', 'Team', 'Opponent', 'Rolling_GD_5', 'Euro_DNA', 'Season_PPG']
    opp_stats = df[cols_to_mirror].copy()
    opp_stats.columns = ['Date', 'Opponent', 'Team', 'Opp_Rolling_GD_5', 'Opp_Euro_DNA', 'Opp_Season_PPG']
    df = df.merge(opp_stats, on=['Date', 'Team', 'Opponent'], how='left')

    df['Form_Diff'] = df['Rolling_GD_5'] - df['Opp_Rolling_GD_5'].fillna(0)
    df['DNA_Diff'] = df['Euro_DNA'] - df['Opp_Euro_DNA'].fillna(0)
    df['PPG_Diff'] = df['Season_PPG'] - df['Opp_Season_PPG'].fillna(0)
    df['Elo_Diff'] = df['Team_Elo'] - df['Opponent_Elo']

    df = df.drop(columns=['GD', 'pts', 'Opp_Rolling_GD_5', 'Opp_Euro_DNA', 'Opp_Season_PPG'])
    return df


FEATURES = ['Elo_Diff', 'Form_Diff', 'DNA_Diff', 'PPG_Diff', 'League_Weight']


# ============================================================
# 5. MODEL TRAINING
# ============================================================

def train_model(df, train_cutoff_date='2017-06-01'):
    """Train an XGBoost classifier on matches before the cutoff date, so
    evaluation on later brackets reflects genuine out-of-sample prediction."""
    train_mask = df['Date'] < train_cutoff_date
    model = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
    model.fit(df.loc[train_mask, FEATURES], df.loc[train_mask, 'Is_Win'])
    return model


# ============================================================
# 6. BRACKET PREDICTION
# ============================================================

def get_team_stats(df, team_name, season):
    """Pull a team's most recent known feature values for the given season,
    falling back to neutral defaults for teams with no prior history."""
    stats = df[(df['Team'] == team_name) & (df['season'] == season)].tail(1)
    if stats.empty:
        return {'Elo': 1500, 'Form': 0, 'DNA': 0.2, 'PPG': 1.0, 'Weight': 1.0}
    return {
        'Elo': stats['Team_Elo'].values[0], 'Form': stats['Rolling_GD_5'].values[0],
        'DNA': stats['Euro_DNA'].values[0], 'PPG': stats['Season_PPG'].values[0],
        'Weight': stats['League_Weight'].values[0],
    }


def predict_winner(df, model, t1, t2, season):
    """Predict the winner of a single tie by evaluating both team
    perspectives and combining them, rather than relying on a single
    directional prediction."""
    s1, s2 = get_team_stats(df, t1, season), get_team_stats(df, t2, season)
    f1 = np.array([[s1['Elo'] - s2['Elo'], s1['Form'] - s2['Form'],
                     s1['DNA'] - s2['DNA'], s1['PPG'] - s2['PPG'], s1['Weight']]])
    f2 = np.array([[s2['Elo'] - s1['Elo'], s2['Form'] - s1['Form'],
                     s2['DNA'] - s1['DNA'], s2['PPG'] - s1['PPG'], s2['Weight']]])
    p1 = model.predict_proba(f1)[:, 1][0]
    p2 = model.predict_proba(f2)[:, 1][0]
    return t1 if (p1 + (1 - p2)) > (p2 + (1 - p1)) else t2


def resolve_team_name(name_str, r16_map, qf_map, sf_map):
    """Translate a placeholder like 'Winner of Team A vs Team B' or
    'Winner of QF1' into the actual team name once that round has been
    resolved, allowing the bracket to be simulated round-by-round."""
    if "Winner of" not in name_str:
        return name_str

    match_r16 = re.search(r"Winner of (.*) vs (.*)", name_str)
    if match_r16:
        key = f"{match_r16.group(1)} vs {match_r16.group(2)}"
        return r16_map.get(key, "Unknown")

    match_qf = re.search(r"Winner of QF(\d+)", name_str)
    if match_qf:
        return qf_map.get(f"QF{match_qf.group(1)}", "Unknown")

    match_sf = re.search(r"Winner of SF(\d+)", name_str)
    if match_sf:
        return sf_map.get(f"SF{match_sf.group(1)}", "Unknown")

    return name_str


def simulate_brackets(df, model, test_data):
    """Simulate every season's full knockout bracket: Round of 16 -> Quarter
    Finals -> Semi Finals -> Final, resolving each round's winners into the
    next round's matchups as they're produced."""
    results = []
    for idx, (season, content) in enumerate(test_data.items()):
        r16_map, qf_map, sf_map = {}, {}, {}
        bracket = {"round_of_16": [], "quarter_finals": [], "semi_finals": [], "final": []}

        for m in content['round_of_16_matchups']:
            winner = predict_winner(df, model, m['team_1'], m['team_2'], season)
            r16_map[f"{m['team_1']} vs {m['team_2']}"] = winner
            bracket["round_of_16"].append({"team_1": m['team_1'], "team_2": m['team_2'], "winner": winner})

        for i, m in enumerate(content['quarter_finals_matchups']):
            t1 = resolve_team_name(m['team_1'], r16_map, {}, {})
            t2 = resolve_team_name(m['team_2'], r16_map, {}, {})
            winner = predict_winner(df, model, t1, t2, season)
            qf_map[f"QF{i + 1}"] = winner
            bracket["quarter_finals"].append({"team_1": t1, "team_2": t2, "winner": winner})

        for i, m in enumerate(content['semi_finals_matchups']):
            t1 = resolve_team_name(m['team_1'], r16_map, qf_map, {})
            t2 = resolve_team_name(m['team_2'], r16_map, qf_map, {})
            winner = predict_winner(df, model, t1, t2, season)
            sf_map[f"SF{i + 1}"] = winner
            bracket["semi_finals"].append({"team_1": t1, "team_2": t2, "winner": winner})

        m = content['final_matchup']
        t1 = resolve_team_name(m['team_1'], r16_map, qf_map, sf_map)
        t2 = resolve_team_name(m['team_2'], r16_map, qf_map, sf_map)
        winner = predict_winner(df, model, t1, t2, season)
        bracket["final"].append({"team_1": t1, "team_2": t2, "winner": winner})

        results.append({"id": idx, "season": season, "predictions": json.dumps(bracket)})

    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    df = load_and_clean_data("Full_Dataset.csv")
    df = normalize_team_names(df)

    league_weights = get_league_weights(df)
    df = apply_league_weights(df, league_weights)
    df = calculate_dynamic_elo(df)
    df = build_features(df)

    model = train_model(df)

    with open("test_matchups.json", "r") as f:
        test_data = json.load(f)

    predictions = simulate_brackets(df, model, test_data)
    pd.DataFrame(predictions).to_csv("submission.csv", index=False)
    print("submission.csv generated successfully.")
