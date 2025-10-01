"""
Main training script for AlphaZero chess AI.
Run this script to start training the model.
"""

import argparse
import torch
from neural_network import create_alphazero_net
from trainer import AlphaZeroTrainingPipeline
from chess_encoder import ChessEncoder


def main():
    parser = argparse.ArgumentParser(description='Train AlphaZero Chess AI')
    
    # Model architecture
    parser.add_argument('--num-residual-blocks', type=int, default=10,
                       help='Number of residual blocks (default: 10, AlphaZero used 19)')
    parser.add_argument('--num-channels', type=int, default=128,
                       help='Number of channels in residual blocks (default: 128, AlphaZero used 256)')
    
    # Training parameters
    parser.add_argument('--iterations', type=int, default=10,
                       help='Number of training iterations (default: 10)')
    parser.add_argument('--games-per-iteration', type=int, default=25,
                       help='Number of self-play games per iteration (default: 25, AlphaZero used 25000)')
    parser.add_argument('--mcts-simulations', type=int, default=200,
                       help='Number of MCTS simulations per move (default: 200, AlphaZero used 800)')
    parser.add_argument('--epochs-per-iteration', type=int, default=5,
                       help='Number of training epochs per iteration (default: 5)')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Training batch size (default: 128)')
    
    # System
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use: cpu, cuda, or auto (default: auto)')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints (default: checkpoints)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume training from')
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Create network
    print(f"\nCreating AlphaZero network...")
    print(f"  Residual blocks: {args.num_residual_blocks}")
    print(f"  Channels: {args.num_channels}")
    
    network = create_alphazero_net(
        num_residual_blocks=args.num_residual_blocks,
        num_channels=args.num_channels
    )
    
    # Load checkpoint if resuming
    if args.resume:
        print(f"\nLoading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        network.load_state_dict(checkpoint['model_state_dict'])
    
    # Create training pipeline
    pipeline = AlphaZeroTrainingPipeline(
        network,
        device=device,
        checkpoint_dir=args.checkpoint_dir
    )
    
    # Print training configuration
    print(f"\nTraining Configuration:")
    print(f"  Iterations: {args.iterations}")
    print(f"  Games per iteration: {args.games_per_iteration}")
    print(f"  MCTS simulations: {args.mcts_simulations}")
    print(f"  Epochs per iteration: {args.epochs_per_iteration}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Checkpoint directory: {args.checkpoint_dir}")
    
    # Run training loop
    print(f"\n{'='*60}")
    print("Starting AlphaZero Training")
    print(f"{'='*60}\n")
    
    try:
        pipeline.run_training_loop(
            num_iterations=args.iterations,
            games_per_iteration=args.games_per_iteration,
            mcts_simulations=args.mcts_simulations,
            epochs_per_iteration=args.epochs_per_iteration
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print("Checkpoint saved. You can resume training with --resume")
    
    print("\nTraining complete!")


if __name__ == '__main__':
    main()

