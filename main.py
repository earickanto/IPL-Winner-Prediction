import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("C:\\Users\\antoe\\Desktop\\IPL_Winner_Prediction\\data\\ipl_2026_deliveries.csv")

# Drop unnecessary columns
df.drop(columns=[
    'striker',
    'bowler',
    'fielder',
    'player_dismissed',
    'date',
    'phase'
], inplace=True)

# Fill null values
df['wicket_type'] = df['wicket_type'].fillna('No Wicket')

# Group total runs by batting team
team_runs = df.groupby('batting_team')['runs_of_bat'].sum()

# Sort values
team_runs = team_runs.sort_values(ascending=False)

# Create graph
plt.figure(figsize=(10,5))

sns.barplot(
    x=team_runs.index,
    y=team_runs.values
)

# Labels
plt.title("Total Runs by Batting Teams")
plt.xlabel("Teams")
plt.ylabel("Runs")

# Rotate names
plt.xticks(rotation=45)

# Show graph
plt.show() 

# Count wickets by bowling team
wickets = df[df['wicket_type'] != 'No Wicket']

wicket_count = wickets.groupby('bowling_team')['wicket_type'].count()

# Sort values
wicket_count = wicket_count.sort_values(ascending=False)

# Create graph
plt.figure(figsize=(10,5))

sns.barplot(
    x=wicket_count.index,
    y=wicket_count.values
)

# Labels
plt.title("Total Wickets by Bowling Teams")
plt.xlabel("Teams")
plt.ylabel("Wickets")

plt.xticks(rotation=45)

plt.show() 

# Venue wise total runs
venue_runs = df.groupby('venue')['runs_of_bat'].sum()

# Sort values
venue_runs = venue_runs.sort_values(ascending=False)

# Top 10 venues only
venue_runs = venue_runs.head(10)

# Create graph
plt.figure(figsize=(12,5))

sns.barplot(
    x=venue_runs.index,
    y=venue_runs.values
)

# Labels
plt.title("Top Venues by Total Runs")
plt.xlabel("Venue")
plt.ylabel("Runs")

# Rotate labels
plt.xticks(rotation=75)

# Show graph
plt.show()  

# Current score calculation
df['current_score'] = (
    df.groupby('match_id')['runs_of_bat']
    .cumsum()
)

# Show result
print("\nCURRENT SCORE FEATURE:")
print(df[['match_id', 'over', 'runs_of_bat', 'current_score']].head(20))  

# Create wicket column
df['is_wicket'] = df['wicket_type'].apply(
    lambda x: 0 if x == 'No Wicket' else 1
)

# Calculate wickets fallen
df['wickets_fallen'] = (
    df.groupby('match_id')['is_wicket']
    .cumsum()
)

# Show output
print("\nWICKETS FALLEN FEATURE:")
print(df[['over', 'wicket_type', 'wickets_fallen']].head(30))

# Wickets left
df['wickets_left'] = 10 - df['wickets_fallen']

# Show output
print("\nWICKETS LEFT FEATURE:")
print(df[['over', 'wickets_fallen', 'wickets_left']].head(30)) 

# Correct balls bowled calculation
df['over_part'] = df['over'].astype(str).str.split('.').str[0].astype(int)

df['ball_part'] = df['over'].astype(str).str.split('.').str[1].astype(int)

df['balls_bowled'] = (df['over_part'] * 6) + df['ball_part']

# Show output
print("\nBALLS BOWLED FEATURE:")
print(df[['over', 'balls_bowled']].head(30)) 

# Balls left
df['balls_left'] = 120 - df['balls_bowled']

# Show output
print("\nBALLS LEFT FEATURE:")
print(df[['over', 'balls_bowled', 'balls_left']].head(30))

# Current Run Rate
df['current_run_rate'] = (
    df['current_score'] * 6
) / df['balls_bowled']

# Replace infinity values
df['current_run_rate'] = df['current_run_rate'].fillna(0)

# Show output
print("\nCURRENT RUN RATE FEATURE:")
print(df[['over', 'current_score', 'balls_bowled', 'current_run_rate']].head(30))

# Final score of each match
final_score = (
    df.groupby('match_id')['runs_of_bat']
    .sum()
    .reset_index()
)

# Rename column
final_score.rename(
    columns={'runs_of_bat': 'final_score'},
    inplace=True
)

# Merge with original dataframe
df = df.merge(final_score, on='match_id')

# Show output
print("\nFINAL SCORE FEATURE:")
print(df[['match_id', 'current_score', 'final_score']].head(20)) 

# Final ML dataset
ml_df = df[[
    'batting_team',
    'bowling_team',
    'venue',
    'current_score',
    'wickets_left',
    'balls_left',
    'current_run_rate',
    'final_score'
]]

# Show dataset
print("\nML DATASET:")
print(ml_df.head())

# Shape
print("\nML DATASET SHAPE:")
print(ml_df.shape)


# One Hot Encoding
ml_df = pd.get_dummies(
    ml_df,
    columns=[
        'batting_team',
        'bowling_team',
        'venue'
    ]
)

# Show encoded dataset
print("\nENCODED DATASET:")
print(ml_df.head())

# Shape after encoding
print("\nENCODED SHAPE:")
print(ml_df.shape)  


# Keep only realistic prediction situations
ml_df = ml_df[
    (ml_df['balls_left'] >= 30)
]

# Features and target
X = ml_df.drop('final_score', axis=1)

y = ml_df['final_score']

# Show shapes
print("\nX SHAPE:")
print(X.shape)

print("\ny SHAPE:")
print(y.shape)  


from sklearn.model_selection import train_test_split

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Show shapes
print("\nTRAINING DATA:")
print(X_train.shape)

print("\nTESTING DATA:")
print(X_test.shape)

# Create model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")  

# Make predictions
y_pred = model.predict(X_test)

# Show predictions
print("\nPREDICTIONS:")
print(y_pred[:10])  

# Calculate MAE
mae = mean_absolute_error(y_test, y_pred)

# Calculate R2 Score
r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION")

print("Mean Absolute Error:", mae)

print("R2 Score:", r2) 

# Create sample match situation
sample_data = {
    'current_score': [150],
    'wickets_left': [8],
    'balls_left': [24],
    'current_run_rate': [9.5]
}

# Convert to dataframe
sample_df = pd.DataFrame(sample_data)

# Add missing columns from training data
for col in X.columns:
    
    if col not in sample_df.columns:
        sample_df[col] = 0

# Arrange columns properly
sample_df = sample_df[X.columns]

# Predict final score
prediction = model.predict(sample_df)

print("\nLIVE MATCH PREDICTION")
print("Predicted Final Score:", int(prediction[0])) 

import pickle

# Save model
pickle.dump(
    model,
    open('models/ipl_score_predictor.pkl', 'wb')
)

print("MODEL SAVED SUCCESSFULLY")