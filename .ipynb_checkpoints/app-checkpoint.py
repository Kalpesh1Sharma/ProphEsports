import streamlit as st
import pandas as pd
import joblib
from collections import Counter

# --- Load Saved Models and Data ---
try:
    model = joblib.load('prediction_model.joblib')
    kmeans = joblib.load('kmeans_model.joblib')
    scaler = joblib.load('scaler.joblib')
    player_data = pd.read_csv('final_player_data.csv')
except FileNotFoundError:
    st.error("Error: Model or data files not found. Please make sure the .joblib and .csv files are in the same folder as app.py.")
    st.stop()

# --- Pre-compute Average Stats for Each Player ---
numeric_cols = player_data.select_dtypes(include=['number']).columns
player_avg_stats = player_data.groupby('playername')[numeric_cols].mean()
player_positions = player_data.groupby('playername')['position'].agg(lambda x: x.mode().iloc[0])
player_avg_stats = player_avg_stats.join(player_positions)

# --- Helper Functions ---

# --- (FIX) Added the missing function definition here ---
def get_team_rosters(data):
    """Creates a dictionary mapping team names to their 5-player rosters."""
    if 'teamname' not in data.columns:
        return {}
    rosters = {}
    teams = data['teamname'].dropna().unique()
    for team in teams:
        # Find the 5 players with the most games for each team
        top_players = data[data['teamname'] == team]['playername'].value_counts().nlargest(5).index.tolist()
        if len(top_players) == 5:
            rosters[team] = top_players
    return rosters

def generate_strategic_recommendation(archetypes):
    """Analyzes a list of archetypes and returns a strategic summary."""
    counts = Counter(archetypes)
    recommendation = ""
    if counts['The Hyper-Carry'] >= 1:
        recommendation += "This composition is built around a powerful **Hyper-Carry**. Their primary win condition is to protect this player, funnel resources to them, and enable them to take over in the late-game team fights. "
    if counts['The Finisher'] >= 2:
        recommendation += "With two **Finishers**, this team excels at skirmishes and picking off isolated targets. Their strategy likely revolves around creating chaos and capitalizing on enemy mistakes. "
    if counts['The Enabler'] >= 2:
        recommendation += "With two **Enablers**, the team boasts excellent map control and setup potential. They will likely win through superior vision and by initiating favorable fights. "
    if counts['The Frontliner'] >= 2:
        recommendation += "This is a durable, team-fight-oriented composition. They will look for direct 5v5 engagements where their multiple **Frontliners** can absorb damage and disrupt the enemy team. "
    if not recommendation:
        recommendation = "This is a well-balanced composition. Their strategy will likely be flexible and adapt to the flow of the game."
    return recommendation

def predict_winner(team_a_stats, team_b_stats):
    team_a_avg = team_a_stats.mean().values.reshape(1, -1)
    prob_a_win = model.predict_proba(team_a_avg)[0][1]
    team_b_avg = team_b_stats.mean().values.reshape(1, -1)
    prob_b_win = model.predict_proba(team_b_avg)[0][1]
    win_probability_a = prob_a_win / (prob_a_win + prob_b_win + 1e-9)
    return win_probability_a

def get_archetypes(team_stats):
    cluster_features = ['kda', 'dpm', 'totalgold', 'visionscore', 'damagetochampions']
    team_cluster_data = team_stats[cluster_features]
    scaled_data = scaler.transform(team_cluster_data)
    labels = kmeans.predict(scaled_data)
    archetype_map = {0: 'The Frontliner', 1: 'The Enabler', 2: 'The Finisher', 3: 'The Hyper-Carry'}
    return [archetype_map[label] for label in labels]

# --- Streamlit App UI ---
st.set_page_config(layout="wide")
st.title('Esports Match Predictor & Strategy Tool')

team_rosters = get_team_rosters(player_data)
team_names = ["- Select a Team -"] + sorted(team_rosters.keys())
unique_players = sorted(player_avg_stats.index)

st.header('Step 1: Select Teams')
col1, col2 = st.columns(2)

with col1:
    st.subheader('Team A')
    team_a_selection = st.selectbox("Select a pre-defined team (optional)", options=team_names, key='team_a_select')
    team_a_manual_players = st.multiselect('Or select 5 players manually:', unique_players, key='team_a_multi', default=team_rosters.get(team_a_selection), max_selections=5)

with col2:
    st.subheader('Team B')
    team_b_selection = st.selectbox("Select a pre-defined team (optional)", options=team_names, key='team_b_select')
    team_b_manual_players = st.multiselect('Or select 5 players manually:', unique_players, key='team_b_multi', default=team_rosters.get(team_b_selection), max_selections=5)

# --- Prediction Logic with Prioritization ---
if st.button('Predict Match Outcome', type="primary"):
    if team_a_selection != "- Select a Team -": team_a_players = team_rosters[team_a_selection]
    else: team_a_players = team_a_manual_players

    if team_b_selection != "- Select a Team -": team_b_players = team_rosters[team_b_selection]
    else: team_b_players = team_b_manual_players

    if len(team_a_players) == 5 and len(team_b_players) == 5:
        st.header('Step 2: Prediction and Strategy')
        team_a_stats = player_avg_stats.loc[team_a_players]
        team_b_stats = player_avg_stats.loc[team_b_players]

        prediction_features = ['kills', 'deaths', 'assists', 'kda', 'goldat15', 'csat15','dpm', 'totalgold', 'visionscore', 'gold_delta_vs_role', 'cs_delta_vs_role']
        win_prob_a = predict_winner(team_a_stats[prediction_features], team_b_stats[prediction_features])
        win_prob_b = 1 - win_prob_a

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.subheader('Prediction')
            st.metric(label="Team A Win Probability", value=f"{win_prob_a:.1%}")
            st.metric(label="Team B Win Probability", value=f"{win_prob_b:.1%}")

        with res_col2:
            st.subheader('Strategic Insight')
            if win_prob_a > win_prob_b:
                winning_team_name = "Team A"; winning_team_stats = team_a_stats
            else:
                winning_team_name = "Team B"; winning_team_stats = team_b_stats
            
            st.write(f"**{winning_team_name} is predicted to win.** Their strategic composition is:")
            
            archetypes = get_archetypes(winning_team_stats)
            strategy_df = pd.DataFrame({'Player': winning_team_stats.index, 'Position': winning_team_stats['position'], 'Archetype': archetypes})
            st.table(strategy_df.set_index('Player'))
            
            st.subheader("Generated Strategy")
            recommendation = generate_strategic_recommendation(archetypes)
            st.info(recommendation)
    else:
        st.error('Please select exactly 5 players for each team.')