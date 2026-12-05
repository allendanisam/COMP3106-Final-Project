import csv

# This function reads the CSV file and sorts the information
def readGames(filename):
  games = []

  with open(filename, newline="") as file:
    for row in csv.DictReader(file):
      teamA = row["team_a"].split("|")
      teamB = row["team_b"].split("|")
      games.append({
        "game_id": int(row["game_id"]),
        "team_a": teamA,
        "team_b": teamB,
        "margin": int(row["score_a"]) - int(row["score_b"])
      })

  return sorted(games, key=lambda game: game["game_id"])

# This function checks if we have already run this matchup before
def sameMatchup(game1, game2):
  return sorted(game1["team_a"]) == sorted(game2["team_a"])

# This function predicts a game's point difference using the average
# result of previous games with the exact same matchup
def matchupAverage(previousGames, game):
  margins = [past["margin"] for past in previousGames if sameMatchup(past, game)]
  
  if len(margins) == 0:
    return None
  
  return sum(margins) / len(margins)

# Similar to the function above it, this one predicts a game's point
# difference but this time, it uses each player's previous games for
# prediction rather than previous identical matchups
def playerAverage(previousGames, game):
  if len(previousGames) == 0:
    return None
  
  totals = {}
  counts = {}

  for past in previousGames:
    for player in past["team_a"]:
      totals[player] = totals.get(player, 0) + past["margin"]
      counts[player] = counts.get(player, 0) + 1
    for player in past["team_b"]:
      totals[player] = totals.get(player, 0) - past["margin"]
      counts[player] = counts.get(player, 0) + 1

  teamA = sum(totals[player] / counts[player] for player in game["team_a"]) / 3
  teamB = sum(totals[player] / counts[player] for player in game["team_b"]) / 3

  return (teamA-teamB) / 2

# Check how accurate the predictions were from each baseline
def evaluate(games):
  identicalErrs = []
  playerErrs = []
  identicalWins = 0
  playerWins = 0

  for i in range(len(games)):
    previousGames = games[:i]
    actual = games[i]["margin"]
    identical = matchupAverage(previousGames, games[i])
    if identical is not None:
      player = playerAverage(previousGames, games[i])
      identicalErrs.append(abs(identical-actual))
      playerErrs.append(abs(player-actual))
      if identical*actual > 0:
        identicalWins += 1
      if player*actual > 0:
        playerWins += 1

  count = len(identicalErrs)
  print("\nFinal Evaluation")
  print(f"Games with a previous identical matchup: {count}/{len(games)}")
  print(f"Identical matchup average: MAE {sum(identicalErrs)/count:.2f}, winner accuracy {100*identicalWins/count:.1f}%")
  print(f"Player performance average: MAE {sum(playerErrs)/count:.2f}, winner accuracy {100*playerWins/count:.1f}%")

# THE MAIN FUNCTION
def main():
  games = readGames("data/mba-games.csv")
  print("\nResults for each unique matchup (Team A contains Allen):")

  matchups = []
  for game in games:
    if not any(sameMatchup(game, old) for old in matchups):
      matchups.append(game)
  for game in matchups:
    matching = [past for past in games if sameMatchup(past, game)]
    average = matchupAverage(games, game)
    teamA = ", ".join(game["team_a"])
    print(f"{teamA:30s} {len(matching):2d} games, average margin {average:+.2f}")

  evaluate(games)

if __name__ == "__main__":
  main()
