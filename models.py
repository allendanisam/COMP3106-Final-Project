from baseline import readGames, matchupAverage, playerAverage
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

players = ["Allen", "Ephraim", "Erwin", "Jeril", "Josh", "Mathews"]

# This function represents a matchup using the players on each team
def gameFeatures(game):
  return [1 if player in game["team_a"] else -1 for player in players]

# Train the two models using previous game results
def trainModels(previousGames):
  features = [gameFeatures(game) for game in previousGames]
  margins = [game["margin"] for game in previousGames]

  ridge = Ridge(alpha=1.0, fit_intercept=False)
  ridge.fit(features, margins)

  neighbors = KNeighborsRegressor(n_neighbors=min(3, len(previousGames)))
  neighbors.fit(features, margins)

  return ridge, neighbors

# Predict the point difference for a given matchup
def predictMargin(model, game):
  return float(model.predict([gameFeatures(game)])[0])

# Compare both models against the Week 1 prediction baselines
def evaluateModels(games):
  names = ["Identical matchup average", "Player performance average",
           "Ridge regression", "Nearest neighbours"]
  errors = {name: [] for name in names}
  correctWins = {name: 0 for name in names}

  for i in range(1, len(games)):
    previousGames = games[:i]
    game = games[i]
    identical = matchupAverage(previousGames, game)

    if identical is not None:
      ridge, neighbors = trainModels(previousGames)
      predictions = {
        "Identical matchup average": identical,
        "Player performance average": playerAverage(previousGames, game),
        "Ridge regression": predictMargin(ridge, game),
        "Nearest neighbours": predictMargin(neighbors, game)
      }

      for name in names:
        predicted = predictions[name]
        actual = game["margin"]
        errors[name].append(abs(predicted - actual))
        if predicted * actual > 0:
          correctWins[name] += 1

  count = len(errors[names[0]])
  print(f"\nWeek 2: Comparing predictions on {count} games with previous identical matchups")
  for name in names:
    mae = sum(errors[name]) / count
    accuracy = 100 * correctWins[name] / count
    print(f"{name:28s} MAE {mae:5.2f}, winner accuracy {accuracy:5.1f}%")


def main():
  games = readGames("data/mba-games.csv")
  evaluateModels(games)

if __name__ == "__main__":
  main()
