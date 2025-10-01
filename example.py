"""
Example script demonstrating how to use the AlphaZero chess AI.
Shows basic usage of the network, MCTS, and training pipeline.
"""

import torch
from neural_network import create_alphazero_net
from chess_encoder import ChessEncoder
from mcts import MCTS
import chess


def example_1_basic_prediction():
    """Example 1: Make a basic prediction with the network."""
    print("=" * 60)
    print("Example 1: Basic Neural Network Prediction")
    print("=" * 60)
    
    # Create a network
    network = create_alphazero_net(num_residual_blocks=5, num_channels=64)
    encoder = ChessEncoder()
    
    # Create a chess position
    board = chess.Board()
    
    # Encode the board
    state = encoder.encode_board(board)
    print(f"\nBoard state shape: {state.shape}")
    
    # Get prediction
    policy_probs, value = network.predict(state)
    print(f"Policy shape: {policy_probs.shape}")
    print(f"Position value: {value:.4f}")
    print(f"Sum of policy probabilities: {policy_probs.sum():.4f}")
    
    # Find top 5 moves according to policy
    top_5_indices = policy_probs.argsort()[-5:][::-1]
    print("\nTop 5 moves by policy probability:")
    for i, idx in enumerate(top_5_indices):
        print(f"  {i+1}. Move index {idx}: {policy_probs[idx]:.4f}")


def example_2_mcts_search():
    """Example 2: Use MCTS to search for best move."""
    print("\n" + "=" * 60)
    print("Example 2: MCTS Search")
    print("=" * 60)
    
    # Create a network
    network = create_alphazero_net(num_residual_blocks=5, num_channels=64)
    encoder = ChessEncoder()
    
    # Create MCTS with fewer simulations for speed
    mcts = MCTS(network, encoder, num_simulations=50, temperature=1.0)
    
    # Start position
    board = chess.Board()
    
    print("\nSearching for best move from starting position...")
    print("(This will take a moment with 50 MCTS simulations)")
    
    # Get best move
    move = mcts.get_move(board)
    
    print(f"\nMCTS selected move: {move}")
    print(f"In algebraic notation: {board.san(move)}")
    
    # Get move probabilities
    move_probs, root_value = mcts.search(board)
    print(f"\nPosition value estimate: {root_value:.4f}")
    print(f"Number of legal moves considered: {len(move_probs)}")
    
    # Show top 5 moves
    sorted_moves = sorted(move_probs.items(), key=lambda x: x[1], reverse=True)
    print("\nTop 5 moves by visit count:")
    for i, (move, prob) in enumerate(sorted_moves[:5]):
        print(f"  {i+1}. {board.san(move)}: {prob:.4f}")


def example_3_quick_training():
    """Example 3: Quick training iteration (for demonstration)."""
    print("\n" + "=" * 60)
    print("Example 3: Quick Training Iteration")
    print("=" * 60)
    
    from trainer import AlphaZeroTrainingPipeline
    from self_play import generate_self_play_data
    
    # Create a small network for fast training
    network = create_alphazero_net(num_residual_blocks=3, num_channels=32)
    
    print("\nGenerating 2 self-play games (this will take a few minutes)...")
    print("Note: Using very small network and few simulations for demonstration")
    
    # Generate just 2 games with minimal simulations
    training_data = generate_self_play_data(
        network,
        num_games=2,
        mcts_simulations=25  # Very few simulations for speed
    )
    
    print(f"\nGenerated {len(training_data)} training examples")
    
    # Create trainer
    pipeline = AlphaZeroTrainingPipeline(network, device='cpu')
    
    print("\nTraining for 2 epochs...")
    losses = pipeline.train_iteration(training_data, epochs=2, batch_size=32)
    
    print("\nTraining complete!")
    print(f"Final losses: {losses[-1]}")


def example_4_save_load_model():
    """Example 4: Save and load a model."""
    print("\n" + "=" * 60)
    print("Example 4: Save and Load Model")
    print("=" * 60)
    
    # Create and save a model
    network = create_alphazero_net(num_residual_blocks=5, num_channels=64)
    
    save_path = "example_model.pt"
    network.save(save_path)
    print(f"\nModel saved to {save_path}")
    
    # Load the model
    loaded_network = create_alphazero_net.load(save_path)
    print(f"Model loaded from {save_path}")
    
    # Verify they produce same output
    encoder = ChessEncoder()
    board = chess.Board()
    state = encoder.encode_board(board)
    
    policy1, value1 = network.predict(state)
    policy2, value2 = loaded_network.predict(state)
    
    print(f"\nOriginal model value: {value1:.6f}")
    print(f"Loaded model value: {value2:.6f}")
    print(f"Difference: {abs(value1 - value2):.10f}")
    
    # Clean up
    import os
    os.remove(save_path)
    print(f"\nCleaned up example file")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("AlphaZero Chess AI - Usage Examples")
    print("=" * 60)
    
    # Run examples
    example_1_basic_prediction()
    example_2_mcts_search()
    
    # Ask before running training example (takes longer)
    print("\n" + "=" * 60)
    response = input("\nRun training example? (takes ~5-10 minutes) [y/N]: ")
    if response.lower() == 'y':
        example_3_quick_training()
    else:
        print("Skipping training example")
    
    example_4_save_load_model()
    
    print("\n" + "=" * 60)
    print("Examples complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Train a model: python train.py --iterations 5 --games-per-iteration 10")
    print("  2. Play against it: python play.py --checkpoint checkpoints/checkpoint_iter_5.pt")
    print("  3. Read README.md for more information")


if __name__ == '__main__':
    main()

