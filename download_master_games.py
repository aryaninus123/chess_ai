"""
Download real master games from Lichess API.
Gets high-rated games (2000+ Elo) for training.
"""

import requests
import time
from tqdm import tqdm


def download_lichess_games(
    output_file='master_games_real.pgn',
    min_rating=2200,
    max_games=5000,
    perfType='blitz'
):
    """
    Download games from Lichess Explorer API.
    
    Args:
        output_file: Where to save PGN file
        min_rating: Minimum player rating
        max_games: Maximum number of games to download
        perfType: Game type (blitz, rapid, classical)
    """
    
    print("="*60)
    print("DOWNLOADING REAL MASTER GAMES FROM LICHESS")
    print("="*60)
    print(f"\nSettings:")
    print(f"  Min Rating: {min_rating}")
    print(f"  Max Games: {max_games}")
    print(f"  Game Type: {perfType}")
    print(f"  Output: {output_file}")
    print("\n" + "="*60)
    
    # Popular top players to get their games
    top_players = [
        'DrNykterstein',  # Magnus Carlsen
        'Hikaru',         # Hikaru Nakamura
        'FabianoCaruana',
        'DanielNaroditsky',
        'GothamChess',
        'GMHess',
        'penguingm1',
        'GMWSO',
        'GingerGM'
    ]
    
    games_written = 0
    
    with open(output_file, 'w') as f:
        for username in tqdm(top_players, desc="Downloading from players"):
            if games_written >= max_games:
                break
            
            # Get games from this player
            url = f"https://lichess.org/api/games/user/{username}"
            params = {
                'max': min(500, max_games - games_written),
                'rated': 'true',
                'perfType': perfType,
                'clocks': 'false',
                'opening': 'false',
                'tags': 'false',
                'moves': 'true'
            }
            
            try:
                response = requests.get(url, params=params, timeout=30, stream=True)
                
                if response.status_code == 200:
                    for line in response.iter_lines():
                        if line:
                            decoded = line.decode('utf-8')
                            f.write(decoded + '\n')
                            
                            # Count games (PGN files have [Event ...] headers)
                            if decoded.startswith('[Event '):
                                games_written += 1
                                
                                if games_written >= max_games:
                                    break
                else:
                    print(f"\nWarning: Failed to get games from {username}: {response.status_code}")
                
                # Rate limiting
                time.sleep(1)
                
            except Exception as e:
                print(f"\nError downloading from {username}: {e}")
                continue
    
    print(f"\n" + "="*60)
    print(f"✓ Downloaded {games_written} games")
    print(f"✓ Saved to: {output_file}")
    print("="*60)
    
    return games_written


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Download Lichess master games')
    parser.add_argument('--output', default='master_games_real.pgn',
                       help='Output PGN file')
    parser.add_argument('--min-rating', type=int, default=2200,
                       help='Minimum player rating')
    parser.add_argument('--max-games', type=int, default=1000,
                       help='Maximum games to download')
    parser.add_argument('--game-type', default='blitz',
                       choices=['bullet', 'blitz', 'rapid', 'classical'],
                       help='Type of games')
    
    args = parser.parse_args()
    
    count = download_lichess_games(
        output_file=args.output,
        min_rating=args.min_rating,
        max_games=args.max_games,
        perfType=args.game_type
    )
    
    if count > 0:
        print(f"\n🎉 Success! Downloaded {count} real master games")
        print(f"\nYou can now use this for training:")
        print(f"  python supervised_trainer.py --pgn-file {args.output}")
    else:
        print("\n❌ No games downloaded. Check your internet connection.")

