import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

STATSBOMB_DATA_PATH = "./open-data/data"
OUTPUT_PATH         = "./data"
os.makedirs(OUTPUT_PATH, exist_ok=True)

TARGET_COMPETITIONS = {
    11: {   # La Liga — all modern seasons
        37:  "La Liga 2004/2005",
        38:  "La Liga 2005/2006",
        39:  "La Liga 2006/2007",
        40:  "La Liga 2007/2008",
        41:  "La Liga 2008/2009",
        21:  "La Liga 2009/2010",
        22:  "La Liga 2010/2011",
        23:  "La Liga 2011/2012",
        24:  "La Liga 2012/2013",
        25:  "La Liga 2013/2014",
        26:  "La Liga 2014/2015",
        4:   "La Liga 2015/2016",
        1:   "La Liga 2016/2017",
        2:   "La Liga 2017/2018",
        27:  "La Liga 2018/2019",
        42:  "La Liga 2019/2020",
        90:  "La Liga 2020/2021",
    },
    16: {   # Champions League
        44:  "UCL 2003/2004",
        37:  "UCL 2004/2005",
        39:  "UCL 2006/2007",
        41:  "UCL 2008/2009",
        21:  "UCL 2009/2010",
        22:  "UCL 2010/2011",
        23:  "UCL 2011/2012",
        24:  "UCL 2012/2013",
        25:  "UCL 2013/2014",
        26:  "UCL 2014/2015",
        27:  "UCL 2015/2016",
        2:   "UCL 2016/2017",
        1:   "UCL 2017/2018",
        4:   "UCL 2018/2019",
    },
    2: {    # Premier League
        27:  "PL 2015/2016",
    },
    9: {    # Bundesliga
        27:  "Bundesliga 2015/2016",
        281: "Bundesliga 2023/2024",
    },
    12: {   # Serie A
        27:  "Serie A 2015/2016",
    },
    43: {   # World Cup
        3:   "World Cup 2018",
        106: "World Cup 2022",
    },
}

LOAD_WEIGHTS = {
    'minutes_played': 1.0,
    'pressures':      0.8,
    'duels':          0.9,
    'carries':        0.5,
    'shots':          0.6,
    'aerial_duels':   1.1,
}

ACWR_HIGH_RISK_THRESHOLD = 1.3


def validate_data_source():
    base_path = Path(STATSBOMB_DATA_PATH)
    matches_path = base_path / "matches"
    events_path = base_path / "events"
    lineups_path = base_path / "lineups"

    if not base_path.exists():
        raise FileNotFoundError(
            f"StatsBomb data folder not found at {base_path.resolve()}.\n"
            "Expected open-data JSON files under ./open-data/data."
        )

    required_paths = [matches_path, events_path, lineups_path]
    missing = [str(p) for p in required_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "StatsBomb data folders are missing:\n"
            f"  {chr(10).join(missing)}\n"
            "Make sure the StatsBomb open-data repository is downloaded into ./open-data."
        )

    sample_match_files = list(matches_path.rglob("*.json"))
    if len(sample_match_files) == 0:
        raise FileNotFoundError(
            "No match JSON files were found under ./open-data/data/matches.\n"
            "The open-data folder appears empty or incomplete."
        )


def load_matches(competition_id: int, season_id: int) -> pd.DataFrame:
    path = Path(STATSBOMB_DATA_PATH) / "matches" / str(competition_id) / f"{season_id}.json"
    with open(path, encoding="utf-8") as f:
        matches = json.load(f)
    df = pd.json_normalize(matches)
    df['season_id']      = season_id
    df['competition_id'] = competition_id
    return df[['match_id', 'match_date', 'home_team.home_team_name',
               'away_team.away_team_name', 'home_score', 'away_score',
               'season_id', 'competition_id']]


def load_events(match_id: int) -> pd.DataFrame:
    path = Path(STATSBOMB_DATA_PATH) / "events" / f"{match_id}.json"
    with open(path, encoding="utf-8") as f:
        events = json.load(f)
    return pd.json_normalize(events)


def load_lineups(match_id: int) -> pd.DataFrame:
    path = Path(STATSBOMB_DATA_PATH) / "lineups" / f"{match_id}.json"
    with open(path, encoding="utf-8") as f:
        lineups = json.load(f)
    rows = []
    for team in lineups:
        for player in team['lineup']:
            rows.append({
                'player_id':     player['player_id'],
                'player_name':   player['player_name'],
                'team_name':     team['team_name'],
                'jersey_number': player['jersey_number'],
            })
    return pd.DataFrame(rows)


def compute_minutes_played(events_df: pd.DataFrame,
                            lineups_df: pd.DataFrame) -> dict:
    minutes = {pid: 90 for pid in lineups_df['player_id']}
    if 'substitution.replacement.id' in events_df.columns:
        subs = events_df[events_df['type.name'] == 'Substitution'].copy()
        for _, sub in subs.iterrows():
            off_id = sub.get('player.id')
            on_id  = sub.get('substitution.replacement.id')
            minute = sub.get('minute', 90)
            if pd.notna(off_id):
                minutes[int(off_id)] = minute
            if pd.notna(on_id):
                minutes[int(on_id)] = 90 - minute
    return minutes


def compute_progressive_carries(player_events: pd.DataFrame) -> int:
    if 'carry.end_location' not in player_events.columns:
        return 0
    carries = player_events[player_events['type.name'] == 'Carry'].copy()
    count = 0
    for _, carry in carries.iterrows():
        start = carry.get('location')
        end   = carry.get('carry.end_location')
        if isinstance(start, list) and isinstance(end, list):
            if end[0] - start[0] >= 10 and end[0] > 60:
                count += 1
    return count


def extract_player_match_stats(events_df, lineups_df, match_id, match_date):
    stats   = []
    players = lineups_df[['player_id', 'player_name', 'team_name']].drop_duplicates()
    minutes = compute_minutes_played(events_df, lineups_df)

    for _, player in players.iterrows():
        pid      = player['player_id']
        p_events = events_df[events_df['player.id'] == pid]
        if len(p_events) == 0:
            continue

        type_counts  = p_events['type.name'].value_counts()
        aerial_duels = len(p_events[
            (p_events['type.name'] == 'Duel') &
            (p_events.get('duel.type.name', pd.Series()) == 'Aerial Lost')
        ])

        xg = p_events['shot.statsbomb_xg'].sum() if 'shot.statsbomb_xg' in p_events.columns else 0.0
        xa = p_events['pass.goal_assist'].sum()   if 'pass.goal_assist'  in p_events.columns else 0.0

        stats.append({
            'match_id':            match_id,
            'match_date':          match_date,
            'player_id':           pid,
            'player_name':         player['player_name'],
            'team_name':           player['team_name'],
            'minutes_played':      minutes.get(pid, 0),
            'pressures':           type_counts.get('Pressure', 0),
            'carries':             type_counts.get('Carry',    0),
            'shots':               type_counts.get('Shot',     0),
            'duels':               type_counts.get('Duel',     0),
            'aerial_duels':        aerial_duels,
            'passes':              type_counts.get('Pass',     0),
            'progressive_carries': compute_progressive_carries(p_events),
            'xg':                  round(xg, 4),
            'xa':                  round(xa, 4),
        })
    return pd.DataFrame(stats)


def compute_mlu(row):
    minutes_factor = row['minutes_played'] / 90.0 if row['minutes_played'] > 0 else 0
    raw_load = (
        row['pressures']    * LOAD_WEIGHTS['pressures']    +
        row['duels']        * LOAD_WEIGHTS['duels']        +
        row['carries']      * LOAD_WEIGHTS['carries']      +
        row['shots']        * LOAD_WEIGHTS['shots']        +
        row['aerial_duels'] * LOAD_WEIGHTS['aerial_duels']
    )
    return round((row['minutes_played'] * LOAD_WEIGHTS['minutes_played']) + (raw_load * minutes_factor), 2)


def engineer_acwr_features(player_df):
    df = player_df.sort_values('match_date').copy()
    df['match_date'] = pd.to_datetime(df['match_date'])

    for col in ['acute_load_7d', 'chronic_load_28d', 'acwr', 'cumulative_load']:
        df[col] = 0.0
    df['rest_index']       = np.nan
    df['matches_last_28d'] = 0

    for i in range(len(df)):
        current_date = df.iloc[i]['match_date']
        history      = df.iloc[:i]

        if len(history) == 0:
            df.iloc[i, df.columns.get_loc('cumulative_load')] = df.iloc[i]['mlu']
            continue

        df.iloc[i, df.columns.get_loc('rest_index')] = (
            current_date - history.iloc[-1]['match_date']
        ).days

        acute_window  = history[history['match_date'] >= (current_date - pd.Timedelta(days=7))]
        chronic_window = history[history['match_date'] >= (current_date - pd.Timedelta(days=28))]

        acute_load   = acute_window['mlu'].sum()
        chronic_load = chronic_window['mlu'].sum() / 4.0 if len(chronic_window) >= 2 else np.nan
        acwr         = acute_load / chronic_load if (pd.notna(chronic_load) and chronic_load > 0) else np.nan

        df.iloc[i, df.columns.get_loc('acute_load_7d')]    = round(acute_load, 2)
        df.iloc[i, df.columns.get_loc('chronic_load_28d')] = round(chronic_load, 2) if pd.notna(chronic_load) else np.nan
        df.iloc[i, df.columns.get_loc('acwr')]             = round(acwr, 4) if pd.notna(acwr) else np.nan
        df.iloc[i, df.columns.get_loc('cumulative_load')]  = round(history['mlu'].sum() + df.iloc[i]['mlu'], 2)
        df.iloc[i, df.columns.get_loc('matches_last_28d')] = len(chronic_window)

    df['high_risk'] = (df['acwr'] > ACWR_HIGH_RISK_THRESHOLD).astype(int)
    return df


def compute_performance_delta(player_df):
    df               = player_df.sort_values('match_date').copy()
    df['perf_score'] = df['xg'] + df['xa'] + (df['progressive_carries'] / 10.0)
    df['perf_rolling_avg'] = (
        df['perf_score'].shift(1).rolling(window=5, min_periods=2).mean()
    )
    df['performance_delta'] = np.where(
        df['perf_rolling_avg'] > 0,
        (df['perf_score'] - df['perf_rolling_avg']) / df['perf_rolling_avg'],
        np.nan
    )
    return df


def add_prematch_features(player_df):
    """
    Build pre-match feature snapshots using only information known
    before kickoff of the current match.
    """
    df = player_df.sort_values('match_date').copy()

    # Lagged form/workload proxies from the previous completed match.
    df['prev_minutes_played'] = df['minutes_played'].shift(1)
    df['prev_pressures'] = df['pressures'].shift(1)
    df['prev_duels'] = df['duels'].shift(1)
    df['prev_carries'] = df['carries'].shift(1)
    df['prev_performance_delta'] = df['performance_delta'].shift(1)

    return df


def run_pipeline():
    print("=" * 60)
    print("AthleteIQ — Data Pipeline (Multi-Competition)")
    print("=" * 60)
    validate_data_source()

    all_player_matches = []
    total_competitions = len(TARGET_COMPETITIONS)
    total_seasons      = sum(len(s) for s in TARGET_COMPETITIONS.values())
    print(f"Loading {total_competitions} competitions, {total_seasons} seasons")

    for competition_id, seasons in TARGET_COMPETITIONS.items():
        for season_id, season_name in seasons.items():
            print(f"\nLoading: {season_name}")

            try:
                matches = load_matches(competition_id, season_id)
            except FileNotFoundError:
                print(f"  Not found, skipping")
                continue

            print(f"  {len(matches)} matches")

            for _, match in tqdm(matches.iterrows(), total=len(matches), desc=f"  {season_name}"):
                try:
                    events_df  = load_events(match['match_id'])
                    lineups_df = load_lineups(match['match_id'])
                    stats_df   = extract_player_match_stats(
                                    events_df, lineups_df,
                                    match['match_id'], match['match_date'])
                    stats_df['season_id']      = season_id
                    stats_df['season_name']    = season_name
                    stats_df['competition_id'] = competition_id
                    all_player_matches.append(stats_df)
                except Exception as e:
                    print(f"  Match {match['match_id']} failed: {e}")
                    continue

    print(f"\nCombining all records...")
    if len(all_player_matches) == 0:
        raise RuntimeError(
            "No player-match records were extracted. "
            "All configured seasons were skipped. "
            "Verify that StatsBomb open-data files exist in ./open-data/data."
        )
    df = pd.concat(all_player_matches, ignore_index=True)
    print(f"  Raw records: {len(df):,}")

    df = df[df['minutes_played'] > 0].copy()
    print(f"  After removing non-players: {len(df):,}")

    print(f"\nComputing MLU...")
    df['mlu'] = df.apply(compute_mlu, axis=1)

    print(f"\nEngineering ACWR features per player...")
    players = df['player_id'].unique()
    print(f"  Unique players: {len(players):,}")

    processed = []
    for pid in tqdm(players, desc="  Players"):
        player_data = df[df['player_id'] == pid].copy()
        if len(player_data) < 3:
            continue
        player_data = engineer_acwr_features(player_data)
        player_data = compute_performance_delta(player_data)
        player_data = add_prematch_features(player_data)
        processed.append(player_data)

    df_final = pd.concat(processed, ignore_index=True)
    df_clean = df_final.dropna(subset=['acwr', 'chronic_load_28d']).copy()

    high_risk_pct = df_clean['high_risk'].mean() * 100
    print(f"\nTarget distribution:")
    print(f"  High risk (ACWR > 1.3): {high_risk_pct:.1f}%")
    print(f"  Low risk:               {100 - high_risk_pct:.1f}%")

    output_file = os.path.join(OUTPUT_PATH, "player_match_features.csv")
    df_clean.to_csv(output_file, index=False)

    print(f"\nFinal dataset:")
    print(f"  Shape:        {df_clean.shape}")
    print(f"  Players:      {df_clean['player_id'].nunique():,}")
    print(f"  Matches:      {df_clean['match_id'].nunique():,}")
    print(f"  Competitions: {df_clean['competition_id'].nunique()}")
    print(f"  Date range:   {df_clean['match_date'].min()} -> {df_clean['match_date'].max()}")
    print(f"  Saved to:     {output_file}")

    return df_clean


if __name__ == "__main__":
    run_pipeline()