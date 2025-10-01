"""
Self-play game generation for training data.
Games are played by the neural network against itself using MCTS.
"""

import chess
import numpy as np
from tqdm import tqdm
from mcts import MCTS
from chess_encoder import ChessEncoder


class SelfPlayGame:
    """Manages a single self-play game."""
    
    def __init__(self, network, encoder, mcts_simulations=800, temperature=1.0):
        """
        Initialize self-play game.
        
        Args:
            network: AlphaZero neural network
            encoder: ChessEncoder instance
            mcts_simulations: Number of MCTS simulations per move
            temperature: Temperature for move selection
        """
        self.network = network
        self.encoder = encoder
        self.mcts = MCTS(network, encoder, num_simulations=mcts_simulations, temperature=temperature)
        
        self.board = chess.Board()
        self.history = []
        self.game_data = []  # List of (state, policy, value) tuples
        
    def play_game(self, temperature_threshold=30):
        """
        Play a complete self-play game.
        
        Args:
            temperature_threshold: Move number after which to use temperature=0 (deterministic)
            
        Returns:
            List of training examples: [(state, policy_target, value_target), ...]
        """
        move_count = 0
        
        while not self.board.is_game_over():
            # Adjust temperature based on move count
            if move_count < temperature_threshold:
                self.mcts.temperature = 1.0
            else:
                self.mcts.temperature = 0.1  # More deterministic in endgame
            
            # Encode current state
            state = self.encoder.encode_board(self.board, self.history)
            
            # Get move probabilities from MCTS
            action_probs = self.mcts.get_action_probs(self.board, self.history)
            
            # Store state and policy for training
            self.game_data.append((state.copy(), action_probs.copy(), None))
            
            # Select and make move
            move = self.mcts.get_move(self.board, self.history)
            if move is None:
                break
            
            self.history.append(self.board.copy())
            self.board.push(move)
            move_count += 1
            
            # Prevent infinite games
            if move_count > 500:
                break
        
        # Determine game outcome
        result = self.board.result()
        if result == "1-0":
            game_value = 1.0
        elif result == "0-1":
            game_value = -1.0
        else:
            game_value = 0.0
        
        # Assign values to all positions based on game outcome
        training_data = []
        for i, (state, policy, _) in enumerate(self.game_data):
            # Flip value for black's perspective (odd move numbers)
            value = game_value if i % 2 == 0 else -game_value
            training_data.append((state, policy, value))
        
        return training_data, result


class SelfPlayWorker:
    """Generates self-play games for training."""
    
    def __init__(self, network, encoder, mcts_simulations=800):
        """
        Initialize self-play worker.
        
        Args:
            network: AlphaZero neural network
            encoder: ChessEncoder instance
            mcts_simulations: Number of MCTS simulations per move
        """
        self.network = network
        self.encoder = encoder
        self.mcts_simulations = mcts_simulations
        
    def generate_games(self, num_games=100, temperature_threshold=30):
        """
        Generate multiple self-play games.
        
        Args:
            num_games: Number of games to generate
            temperature_threshold: Move number after which to use lower temperature
            
        Returns:
            List of all training examples from all games
        """
        all_training_data = []
        results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0}
        
        for game_num in tqdm(range(num_games), desc="Self-play games"):
            game = SelfPlayGame(self.network, self.encoder, self.mcts_simulations)
            training_data, result = game.play_game(temperature_threshold)
            
            all_training_data.extend(training_data)
            results[result] = results.get(result, 0) + 1
        
        print(f"\nSelf-play results: White wins: {results.get('1-0', 0)}, "
              f"Black wins: {results.get('0-1', 0)}, Draws: {results.get('1/2-1/2', 0)}")
        print(f"Generated {len(all_training_data)} training examples")
        
        return all_training_data
    
    def save_games(self, training_data, filepath):
        """
        Save training data to disk.
        
        Args:
            training_data: List of (state, policy, value) tuples
            filepath: Path to save the data
        """
        states = np.array([example[0] for example in training_data], dtype=np.float32)
        policies = np.array([example[1] for example in training_data], dtype=np.float32)
        values = np.array([example[2] for example in training_data], dtype=np.float32)
        
        np.savez_compressed(filepath, states=states, policies=policies, values=values)
        print(f"Saved training data to {filepath}")
    
    def load_games(self, filepath):
        """
        Load training data from disk.
        
        Args:
            filepath: Path to load the data from
            
        Returns:
            List of (state, policy, value) tuples
        """
        data = np.load(filepath)
        states = data['states']
        policies = data['policies']
        values = data['values']
        
        training_data = [(states[i], policies[i], values[i]) 
                        for i in range(len(states))]
        
        print(f"Loaded {len(training_data)} training examples from {filepath}")
        return training_data


def generate_self_play_data(network, num_games=100, mcts_simulations=800, save_path=None):
    """
    Convenience function to generate self-play data.
    
    Args:
        network: AlphaZero neural network
        num_games: Number of games to generate
        mcts_simulations: Number of MCTS simulations per move
        save_path: Optional path to save the data
        
    Returns:
        List of training examples
    """
    encoder = ChessEncoder()
    worker = SelfPlayWorker(network, encoder, mcts_simulations)
    training_data = worker.generate_games(num_games)
    
    if save_path:
        worker.save_games(training_data, save_path)
    
    return training_data

