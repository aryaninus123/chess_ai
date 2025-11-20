"""
Supervised learning from master chess games.
Train the neural network on high-quality games before self-play.
"""

import chess
import chess.pgn
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import io
from chess_encoder import ChessEncoder
from neural_network import AlphaZeroNet


class MasterGamesDataset(Dataset):
    """Dataset of positions from master chess games."""
    
    def __init__(self, positions, moves, results):
        """
        Args:
            positions: List of board positions (encoded as tensors)
            moves: List of moves made (as indices)
            results: List of game results (1, 0, -1)
        """
        self.positions = torch.FloatTensor(positions)
        self.moves = torch.LongTensor(moves)
        self.results = torch.FloatTensor(results)
        
    def __len__(self):
        return len(self.positions)
    
    def __getitem__(self, idx):
        return self.positions[idx], self.moves[idx], self.results[idx]


def parse_pgn_games(pgn_file_path, max_games=1000):
    """
    Parse PGN file and extract training data.
    
    Args:
        pgn_file_path: Path to PGN file
        max_games: Maximum number of games to parse
        
    Returns:
        Tuple of (positions, moves, results)
    """
    encoder = ChessEncoder()
    positions = []
    moves = []
    results = []
    
    print(f"Parsing PGN file: {pgn_file_path}")
    
    with open(pgn_file_path) as pgn_file:
        game_count = 0
        
        while game_count < max_games:
            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break
                
            # Get game result
            result_str = game.headers.get("Result", "*")
            if result_str == "1-0":
                game_result = 1.0
            elif result_str == "0-1":
                game_result = -1.0
            elif result_str == "1/2-1/2":
                game_result = 0.0
            else:
                continue  # Skip unfinished games
            
            # Extract positions and moves
            board = game.board()
            for move in game.mainline_moves():
                # Encode position
                position = encoder.encode_board(board)
                
                # Encode move
                move_idx = encoder.encode_move(move)
                
                # Store data
                positions.append(position)
                moves.append(move_idx)
                
                # Assign result from current player's perspective
                if board.turn == chess.WHITE:
                    results.append(game_result)
                else:
                    results.append(-game_result)
                
                # Make move
                board.push(move)
            
            game_count += 1
            if game_count % 100 == 0:
                print(f"Parsed {game_count} games, {len(positions)} positions")
    
    print(f"Total: {len(positions)} positions from {game_count} games")
    return positions, moves, results


def download_sample_master_games():
    """
    Use the curated master games database.
    """
    import os
    import subprocess
    
    pgn_path = 'master_games_curated.pgn'
    
    # Check if file exists
    if not os.path.exists(pgn_path):
        print(f"Creating curated master games database...")
        # Create it if missing
        subprocess.run(['python', 'create_master_games_db.py'], check=False)
    
    print(f"Using curated master games: {pgn_path}")
    return pgn_path


def train_supervised(network, pgn_file, epochs=10, batch_size=128, lr=0.001, device='cpu'):
    """
    Train network on master games using supervised learning.
    
    Args:
        network: AlphaZero neural network
        pgn_file: Path to PGN file with master games
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate
        device: Device to train on
        
    Returns:
        Trained network
    """
    print("\n" + "="*60)
    print("SUPERVISED LEARNING FROM MASTER GAMES")
    print("="*60)
    
    # Parse games
    positions, moves, results = parse_pgn_games(pgn_file, max_games=500)
    
    if len(positions) == 0:
        print("ERROR: No games parsed!")
        return network
    
    # Create dataset and dataloader
    dataset = MasterGamesDataset(positions, moves, results)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Setup training
    network.to(device)
    network.train()
    
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    policy_loss_fn = torch.nn.CrossEntropyLoss()
    value_loss_fn = torch.nn.MSELoss()
    
    print(f"\nTraining on {len(positions)} positions for {epochs} epochs...")
    
    for epoch in range(epochs):
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0
        
        for states, target_moves, target_values in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            states = states.to(device)
            target_moves = target_moves.to(device)
            target_values = target_values.unsqueeze(1).to(device)
            
            # Forward pass
            policy_logits, predicted_values = network(states)
            
            # Calculate losses
            policy_loss = policy_loss_fn(policy_logits, target_moves)
            value_loss = value_loss_fn(predicted_values, target_values)
            loss = policy_loss + value_loss
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Track losses
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1
        
        # Print epoch results
        avg_loss = total_loss / num_batches
        avg_policy = total_policy_loss / num_batches
        avg_value = total_value_loss / num_batches
        
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Policy={avg_policy:.4f}, Value={avg_value:.4f}")
    
    print("\nSupervised training complete!")
    return network


if __name__ == '__main__':
    # Example usage
    print("Supervised Learning Trainer for Chess AI")
    print("-" * 60)
    
    # Create or use existing network
    network = AlphaZeroNet(num_residual_blocks=10, num_channels=128)
    
    # Download/create sample games
    pgn_file = download_sample_master_games()
    
    # Train on master games
    network = train_supervised(network, pgn_file, epochs=5, device='cpu')
    
    # Save improved model
    network.save('checkpoints/supervised_pretrained.pt')
    print("\nModel saved to: checkpoints/supervised_pretrained.pt")

