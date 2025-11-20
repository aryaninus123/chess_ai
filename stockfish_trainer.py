"""
Train against Stockfish - learn from a strong opponent.
Uses LOCAL Stockfish engine (no API limits!)
"""

import chess
import chess.engine
import numpy as np
import torch
from tqdm import tqdm
from chess_encoder import ChessEncoder
from trainer import AlphaZeroTrainer, ChessDataset


# Initialize local Stockfish engine
_stockfish_engine = None

def get_stockfish_engine():
    """Get or create Stockfish engine instance."""
    global _stockfish_engine
    if _stockfish_engine is None:
        try:
            # Try homebrew installation path
            _stockfish_engine = chess.engine.SimpleEngine.popen_uci("/opt/homebrew/bin/stockfish")
            print("✓ Local Stockfish engine initialized")
        except FileNotFoundError:
            # Try default system path
            try:
                _stockfish_engine = chess.engine.SimpleEngine.popen_uci("/usr/local/bin/stockfish")
                print("✓ Local Stockfish engine initialized")
            except FileNotFoundError:
                print("ERROR: Stockfish not found. Install with: brew install stockfish")
                return None
    return _stockfish_engine


def get_stockfish_move(board, depth=10, time_limit=0.1):
    """
    Get best move from LOCAL Stockfish engine.
    
    Args:
        board: chess.Board object
        depth: Search depth (10=strong, 15=very strong, 20=master level)
        time_limit: Time limit in seconds
        
    Returns:
        Move in chess.Move format
    """
    engine = get_stockfish_engine()
    if engine is None:
        return None
    
    try:
        result = engine.play(board, chess.engine.Limit(depth=depth, time=time_limit))
        return result.move
    except Exception as e:
        print(f"Error getting Stockfish move: {e}")
        return None


def play_against_stockfish(network, encoder, stockfish_depth=10, ai_plays_white=True):
    """
    Play one game: AI vs Stockfish.
    
    Args:
        network: AlphaZero neural network
        encoder: ChessEncoder
        stockfish_depth: Stockfish search depth
        ai_plays_white: If True, AI plays white
        
    Returns:
        List of training examples: (state, best_move, result)
    """
    board = chess.Board()
    training_data = []
    move_count = 0
    max_moves = 100
    
    while not board.is_game_over() and move_count < max_moves:
        # Determine whose turn
        ai_turn = (board.turn == chess.WHITE) == ai_plays_white
        
        if ai_turn:
            # AI's move - use neural network
            state = encoder.encode_board(board)
            
            # Get policy from network
            network.eval()
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                policy_logits, value = network(state_tensor)
                policy_probs = torch.softmax(policy_logits, dim=1)[0].numpy()
            
            # Get legal moves and their probabilities
            legal_moves = list(board.legal_moves)
            move_probs = []
            for move in legal_moves:
                move_idx = encoder.encode_move(move)
                if move_idx < len(policy_probs):
                    move_probs.append(policy_probs[move_idx])
                else:
                    move_probs.append(0.0)
            
            # Normalize
            if sum(move_probs) > 0:
                move_probs = np.array(move_probs) / sum(move_probs)
            else:
                move_probs = np.ones(len(legal_moves)) / len(legal_moves)
            
            # Pick move (with some exploration)
            move = np.random.choice(legal_moves, p=move_probs)
            
        else:
            # Stockfish's move
            move = get_stockfish_move(board, depth=stockfish_depth)
            
            if move is None or move not in board.legal_moves:
                # Fallback to random legal move
                move = np.random.choice(list(board.legal_moves))
        
        # If it's AI's turn, store state and Stockfish's recommended move for learning
        if ai_turn:
            # Get what Stockfish would have played
            stockfish_move = get_stockfish_move(board, depth=stockfish_depth)
            
            if stockfish_move and stockfish_move in board.legal_moves:
                state = encoder.encode_board(board)
                move_idx = encoder.encode_move(stockfish_move)
                training_data.append((state, move_idx, None))  # Result filled later
        
        # Make the move
        board.push(move)
        move_count += 1
    
    # Determine result
    result = board.result()
    if result == "1-0":
        game_value = 1.0 if ai_plays_white else -1.0
    elif result == "0-1":
        game_value = -1.0 if ai_plays_white else 1.0
    else:
        game_value = 0.0
    
    # Assign results
    final_training_data = []
    for i, (state, move_idx, _) in enumerate(training_data):
        # Alternate perspective
        value = game_value if i % 2 == 0 else -game_value
        final_training_data.append((state, move_idx, value))
    
    return final_training_data, result


def train_against_stockfish(network, num_games=50, stockfish_depth=10, 
                            epochs_per_batch=3, batch_size=128, device='cpu'):
    """
    Train by playing games against Stockfish and learning from them.
    
    Args:
        network: AlphaZero network
        num_games: Number of games to play
        stockfish_depth: Stockfish strength (10=strong, 15=very strong)
        epochs_per_batch: How many epochs to train after each batch
        batch_size: Training batch size
        device: Device to train on
    """
    print("\n" + "="*60)
    print("TRAINING AGAINST STOCKFISH")
    print("="*60)
    print(f"Playing {num_games} games against Stockfish (depth {stockfish_depth})")
    print("Note: This uses Chess-API.com, please don't overuse it!")
    print("="*60 + "\n")
    
    encoder = ChessEncoder()
    trainer = AlphaZeroTrainer(network, device=device)
    
    all_training_data = []
    results = {"ai_wins": 0, "stockfish_wins": 0, "draws": 0}
    
    for game_num in tqdm(range(num_games), desc="Playing vs Stockfish"):
        # Alternate colors
        ai_plays_white = game_num % 2 == 0
        
        # Play game
        training_data, result = play_against_stockfish(
            network, encoder, stockfish_depth, ai_plays_white
        )
        
        all_training_data.extend(training_data)
        
        # Track results
        if result == "1-0":
            if ai_plays_white:
                results["ai_wins"] += 1
            else:
                results["stockfish_wins"] += 1
        elif result == "0-1":
            if ai_plays_white:
                results["stockfish_wins"] += 1
            else:
                results["ai_wins"] += 1
        else:
            results["draws"] += 1
        
        # Train every 10 games
        if (game_num + 1) % 10 == 0 and len(all_training_data) > 0:
            print(f"\nTraining on {len(all_training_data)} positions...")
            trainer.train(all_training_data, epochs=epochs_per_batch, batch_size=batch_size)
            all_training_data = []  # Clear data
    
    # Final training if any data remains
    if len(all_training_data) > 0:
        print(f"\nFinal training on {len(all_training_data)} positions...")
        trainer.train(all_training_data, epochs=epochs_per_batch, batch_size=batch_size)
    
    print("\n" + "="*60)
    print("RESULTS:")
    print(f"  AI Wins: {results['ai_wins']}")
    print(f"  Stockfish Wins: {results['stockfish_wins']}")
    print(f"  Draws: {results['draws']}")
    print("="*60)
    
    return network


if __name__ == '__main__':
    from neural_network import AlphaZeroNet
    
    print("Stockfish Training for Chess AI")
    print("-" * 60)
    
    # Load existing model or create new
    try:
        network = AlphaZeroNet.load('checkpoints/checkpoint_iter_10.pt')
        print("Loaded existing model")
    except:
        network = AlphaZeroNet(num_residual_blocks=10, num_channels=128)
        print("Created new model")
    
    # Train against Stockfish
    network = train_against_stockfish(
        network, 
        num_games=20,  # Start with just 20 games (API limits)
        stockfish_depth=8,  # Medium strength
        epochs_per_batch=2,
        device='cpu'
    )
    
    # Save improved model
    network.save('checkpoints/stockfish_trained.pt')
    print("\nModel saved to: checkpoints/stockfish_trained.pt")

