from itertools import combinations
from sklearn.model_selection import TimeSeriesSplit

from baseline import readGames, sameMatchup, matchupAverage, playerAverage
from models import players, trainModels, predictMargin

# Getting every possible way of dividing us 6 into teams of 3
def getMatchups():
  matchups = []
  otherPlayers = [player for player in players if player != "Allen"]

  for teammates in combinations(otherPlayers, 2):
    teamA = ["Allen"] + list(teammates)
    teamB = [player for player in players if player not in teamA]
    matchups.append({"team_a": teamA, "team_b": teamB})

  return matchups

# Here I used ridge regression to rank all our matchups in terms of closeness
def rankMatchups(games):
  ridge, neighbors = trainModels(games)
  results = []

  for matchup in getMatchups():
    margin = predictMargin(ridge, matchup)
    results.append((abs(margin), margin, matchup))

  return sorted(results, key=lambda result: result[0])

# Evaluating all our prediction methods against the same games
def crossValidate(games):
  names = ["Identical matchup average", "Player performance average",
           "Ridge regression", "Nearest neighbours"]
  errors = {name: [] for name in names}
  correctWins = {name: 0 for name in names}
  totalTests = 0

  folds = TimeSeriesSplit(n_splits=5)
  for fold, (trainIndexes, testIndexes) in enumerate(folds.split(games), 1):
    training = [games[i] for i in trainIndexes]
    testing = [games[i] for i in testIndexes]
    ridge, neighbors = trainModels(training)
    used = 0

    for game in testing:
      identical = matchupAverage(training, game)
      if identical is None:
        continue

      predictions = {
        "Identical matchup average": identical,
        "Player performance average": playerAverage(training, game),
        "Ridge regression": predictMargin(ridge, game),
        "Nearest neighbours": predictMargin(neighbors, game)
      }

      for name in names:
        predicted = predictions[name]
        actual = game["margin"]
        errors[name].append(abs(predicted - actual))
        if predicted * actual > 0:
          correctWins[name] += 1
      used += 1

    totalTests += len(testing)
    print(f"Fold {fold}: trained on {len(training)} games, tested on {len(testing)} games, compared on {used}")

  count = len(errors[names[0]])
  print(f"\nCross-validation: {count}/{totalTests} test games had a previous identical matchup")
  for name in names:
    mae = sum(errors[name]) / count
    accuracy = 100 * correctWins[name] / count
    print(f"{name:28s} MAE {mae:5.2f}, winner accuracy {accuracy:5.1f}%")

# Check whether the closer predicted matchups were actually that close and not just theory
def evaluateBalance(games):
  closeMargins = []
  otherMargins = []

  for trainIndexes, testIndexes in TimeSeriesSplit(n_splits=5).split(games):
    training = [games[i] for i in trainIndexes]
    topMatchups = [result[2] for result in rankMatchups(training)[:3]]

    for i in testIndexes:
      game = games[i]
      if any(sameMatchup(game, matchup) for matchup in topMatchups):
        closeMargins.append(abs(game["margin"]))
      else:
        otherMargins.append(abs(game["margin"]))

  print("\nChecking the balancing recommendations on the held-out games:")
  print(f"Top 3 predicted matchups: {len(closeMargins)} games, average actual margin {sum(closeMargins)/len(closeMargins):.2f}")
  print(f"Other matchups:         {len(otherMargins)} games, average actual margin {sum(otherMargins)/len(otherMargins):.2f}")

# Final output with team recommendations
def main():
  games = readGames("data/mba-games.csv")
  crossValidate(games)
  evaluateBalance(games)

  print("\nAll 10 matchups ranked by predicted closeness (ridge regression):")
  for i, (difference, margin, matchup) in enumerate(rankMatchups(games), 1):
    teamA = ", ".join(matchup["team_a"])
    teamB = ", ".join(matchup["team_b"])
    print(f"{i:2d}. {teamA:26s} vs {teamB:26s} predicted margin {margin:+.2f}")

if __name__ == "__main__":
  main()
