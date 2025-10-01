"""
Configuration file for AlphaZero Chess AI.
Centralized settings for model architecture and training parameters.
"""


class Config:
    """Configuration class for AlphaZero training."""
    
    # Model Architecture
    NUM_RESIDUAL_BLOCKS = 10  # AlphaZero used 19
    NUM_CHANNELS = 128         # AlphaZero used 256
    INPUT_CHANNELS = 21        # Board representation planes
    
    # MCTS Parameters
    MCTS_SIMULATIONS = 200     # AlphaZero used 800
    C_PUCT = 1.0              # Exploration constant
    TEMPERATURE = 1.0          # Temperature for move selection
    TEMPERATURE_THRESHOLD = 30 # Move number to reduce temperature
    
    # Training Parameters
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    BATCH_SIZE = 128           # AlphaZero used 4096
    EPOCHS_PER_ITERATION = 5
    VALUE_LOSS_WEIGHT = 1.0
    
    # Self-Play Parameters
    GAMES_PER_ITERATION = 25   # AlphaZero used 25,000
    NUM_ITERATIONS = 10        # AlphaZero trained for 100+
    
    # System
    DEVICE = 'auto'            # 'cpu', 'cuda', or 'auto'
    CHECKPOINT_DIR = 'checkpoints'
    NUM_WORKERS = 0            # DataLoader workers
    
    # Inference
    INFERENCE_MCTS_SIMS = 400  # MCTS simulations during play
    INFERENCE_TEMPERATURE = 0.1 # Lower temperature for deterministic play


class QuickTestConfig(Config):
    """Quick configuration for testing (runs in minutes on CPU)."""
    
    NUM_RESIDUAL_BLOCKS = 5
    NUM_CHANNELS = 64
    MCTS_SIMULATIONS = 50
    GAMES_PER_ITERATION = 10
    NUM_ITERATIONS = 3
    BATCH_SIZE = 64
    EPOCHS_PER_ITERATION = 3


class MediumConfig(Config):
    """Medium configuration for GPU training (runs in hours)."""
    
    NUM_RESIDUAL_BLOCKS = 10
    NUM_CHANNELS = 128
    MCTS_SIMULATIONS = 200
    GAMES_PER_ITERATION = 100
    NUM_ITERATIONS = 20
    BATCH_SIZE = 128
    EPOCHS_PER_ITERATION = 5
    DEVICE = 'cuda'


class AlphaZeroConfig(Config):
    """Full AlphaZero configuration (requires significant compute)."""
    
    NUM_RESIDUAL_BLOCKS = 19
    NUM_CHANNELS = 256
    MCTS_SIMULATIONS = 800
    GAMES_PER_ITERATION = 1000  # AlphaZero used 25,000
    NUM_ITERATIONS = 100
    BATCH_SIZE = 256           # AlphaZero used 4096
    EPOCHS_PER_ITERATION = 10
    DEVICE = 'cuda'


def get_config(config_name='default'):
    """
    Get configuration by name.
    
    Args:
        config_name: Name of configuration ('default', 'quick', 'medium', 'alphazero')
        
    Returns:
        Configuration class
    """
    configs = {
        'default': Config,
        'quick': QuickTestConfig,
        'medium': MediumConfig,
        'alphazero': AlphaZeroConfig
    }
    
    return configs.get(config_name, Config)

