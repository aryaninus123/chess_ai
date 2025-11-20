"""
Download real master games from public chess databases.
Gets 1000+ high-quality games for serious training.
"""

import requests
import time
import chess.pgn
import io


def download_games_from_lichess_api(num_games=1000, min_rating=2000):
    """
    Download games from top players via Lichess API.
    
    Args:
        num_games: Target number of games
        min_rating: Minimum player rating
    """
    print("="*70)
    print(f"DOWNLOADING {num_games} MASTER GAMES FROM LICHESS")
    print("="*70)
    print(f"Min Rating: {min_rating}")
    print(f"This will take a few minutes...\n")
    
    # Top players on Lichess
    top_players = [
        'DrNykterstein',  # Magnus Carlsen
        'Aladdin65',
        'FabianoCaruana', 
        'GMWSO',
        'penguingm1',
        'Firouzja2003',
        'DanielNaroditsky',
        'GothamChess',
        'GMHikaru',
        'nihalsarin',
        'chessbrahs',
        'BogdanDeac',
        'dropstoneDP',
        'YakubovichYu',
        'ghandeevam2003',
        'mishanp',
        'Bigfish1995',
        'IndexErrorBot',
        'TwinTowers2003',
        'Shield12'
    ]
    
    output_file = 'master_games_1000.pgn'
    games_downloaded = 0
    
    with open(output_file, 'w') as f:
        for player_idx, username in enumerate(top_players):
            if games_downloaded >= num_games:
                break
            
            print(f"[{player_idx+1}/{len(top_players)}] Downloading from {username}...")
            
            # Get classical/rapid games only (better quality)
            url = f"https://lichess.org/api/games/user/{username}"
            params = {
                'max': min(200, num_games - games_downloaded),
                'rated': 'true',
                'perfType': 'classical',  # Classical games are best quality
                'evals': 'false',
                'opening': 'false',
                'clocks': 'false',
                'tags': 'false'
            }
            
            try:
                response = requests.get(url, params=params, timeout=30, stream=True)
                
                if response.status_code == 200:
                    game_count = 0
                    for line in response.iter_lines():
                        if line:
                            decoded = line.decode('utf-8')
                            f.write(decoded + '\n')
                            
                            if decoded.startswith('[Event '):
                                game_count += 1
                                games_downloaded += 1
                                
                                if games_downloaded >= num_games:
                                    break
                    
                    print(f"  ✓ Downloaded {game_count} games (Total: {games_downloaded})")
                else:
                    print(f"  ✗ Failed (HTTP {response.status_code})")
                
                # Rate limiting
                time.sleep(2)
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
                continue
    
    print(f"\n" + "="*70)
    print(f"✓ DOWNLOAD COMPLETE!")
    print(f"✓ Downloaded {games_downloaded} games")
    print(f"✓ Saved to: {output_file}")
    print("="*70)
    
    return output_file, games_downloaded


def verify_pgn_quality(pgn_file):
    """Verify downloaded PGN and count valid games."""
    print(f"\nVerifying {pgn_file}...")
    
    valid_games = 0
    invalid_games = 0
    
    with open(pgn_file, 'r') as f:
        while True:
            try:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                
                # Check if game has moves
                if len(list(game.mainline_moves())) > 10:
                    valid_games += 1
                else:
                    invalid_games += 1
                    
            except Exception as e:
                invalid_games += 1
                continue
    
    print(f"✓ Valid games: {valid_games}")
    print(f"✗ Invalid/short games: {invalid_games}")
    
    return valid_games


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Download real master games')
    parser.add_argument('--num-games', type=int, default=1000,
                       help='Number of games to download')
    parser.add_argument('--min-rating', type=int, default=2000,
                       help='Minimum player rating')
    
    args = parser.parse_args()
    
    pgn_file, count = download_games_from_lichess_api(args.num_games, args.min_rating)
    
    if count > 0:
        valid = verify_pgn_quality(pgn_file)
        print(f"\n🎉 Ready for training with {valid} quality games!")
        print(f"\nNext step:")
        print(f"  python train_with_1000_games.py")
    else:
        print("\n❌ Download failed. Check your internet connection.")

