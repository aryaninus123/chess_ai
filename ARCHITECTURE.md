# AlphaZero Chess AI - Architecture Overview

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     AlphaZero Chess AI                       │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────┐
│   Chess Position    │
│   (python-chess)    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│   Chess Encoder     │  ← Converts board → 21×8×8 tensor
│  (chess_encoder.py) │    - 12 planes: pieces
└──────────┬──────────┘    - 2 planes: repetitions
           │               - 7 planes: metadata
           ▼
┌─────────────────────────────────────────────────────┐
│            AlphaZero Neural Network                  │
│           (neural_network.py)                        │
│                                                      │
│  Input: 21 × 8 × 8                                   │
│     ↓                                                │
│  Initial Conv Block (3×3)                            │
│     ↓                                                │
│  Residual Tower (N blocks)                           │
│  ┌─────────────────────┐                            │
│  │  Conv 3×3 → BN → ReLU │                          │
│  │  Conv 3×3 → BN        │                          │
│  │  Add Residual         │                          │
│  └─────────────────────┘                            │
│     ↓                                                │
│  ┌─────────────┬─────────────┐                      │
│  ▼             ▼             ▼                       │
│  Policy Head   Value Head                            │
│  Conv 1×1      Conv 1×1                              │
│  FC Layer      FC → ReLU                             │
│  ↓             FC → Tanh                             │
│  Move Probs    Position Value                        │
│  (4672)        [-1, 1]                               │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼
        ┌──────────────────────┐
        │  Monte Carlo Tree    │
        │  Search (mcts.py)    │
        │                      │
        │  1. Selection        │
        │  2. Expansion        │
        │  3. Evaluation       │
        │  4. Backup           │
        └──────────┬───────────┘
                   │
                   ▼
            ┌─────────────┐
            │  Best Move  │
            └─────────────┘
```

## Training Pipeline

```
┌────────────────────────────────────────────────────────┐
│              Training Loop (trainer.py)                 │
│                                                         │
│  ┌──────────────────────────────────────────┐          │
│  │  Iteration N                              │          │
│  │                                           │          │
│  │  1. Self-Play (self_play.py)              │          │
│  │     ┌─────────────────────────────┐       │          │
│  │     │ Play M games                 │       │          │
│  │     │ Current Net + MCTS           │       │          │
│  │     │                              │       │          │
│  │     │ For each position:           │       │          │
│  │     │  - Store state               │       │          │
│  │     │  - Store MCTS policy         │       │          │
│  │     │  - Store game outcome        │       │          │
│  │     └─────────────────────────────┘       │          │
│  │                                           │          │
│  │  2. Training                              │          │
│  │     ┌─────────────────────────────┐       │          │
│  │     │ Create dataset from games    │       │          │
│  │     │                              │       │          │
│  │     │ For E epochs:                │       │          │
│  │     │   For each batch:            │       │          │
│  │     │     - Forward pass           │       │          │
│  │     │     - Policy loss (CE)       │       │          │
│  │     │     - Value loss (MSE)       │       │          │
│  │     │     - Backward pass          │       │          │
│  │     │     - Update weights         │       │          │
│  │     └─────────────────────────────┘       │          │
│  │                                           │          │
│  │  3. Save Checkpoint                       │          │
│  └──────────────────────────────────────────┘          │
│                                                         │
│  Repeat for N iterations                                │
└────────────────────────────────────────────────────────┘
```

## MCTS Algorithm Detail

```
MCTS Search (from position S):

1. Selection
   ┌─────────────────────────────────────┐
   │ Start at root                        │
   │ While not leaf:                      │
   │   Select child with highest UCB:     │
   │   UCB = Q + c*P*sqrt(N_parent)/N     │
   │   where:                             │
   │     Q = average value                │
   │     P = prior probability (policy)   │
   │     N = visit count                  │
   └─────────────────────────────────────┘

2. Expansion
   ┌─────────────────────────────────────┐
   │ At leaf node L:                      │
   │   - Get policy P, value V from NN    │
   │   - Create child nodes for all       │
   │     legal moves with priors from P   │
   └─────────────────────────────────────┘

3. Backup
   ┌─────────────────────────────────────┐
   │ Propagate value V up the tree:       │
   │   For each node in path:             │
   │     - Increment visit count          │
   │     - Add V to value sum             │
   │     - Flip V for opponent            │
   └─────────────────────────────────────┘

4. After N simulations:
   ┌─────────────────────────────────────┐
   │ Return move probabilities:           │
   │   π(a|s) ∝ N(s,a)^(1/τ)             │
   │   where:                             │
   │     N(s,a) = visit count of move a   │
   │     τ = temperature                  │
   └─────────────────────────────────────┘
```

## Data Flow

### Training Data Generation

```
Chess Position
      ↓
  [Encoder]
      ↓
State Tensor (21×8×8)
      ↓
  [Neural Net]
      ↓
Policy Probs (4672) + Value (scalar)
      ↓
   [MCTS]
      ↓
Improved Policy (4672)
      ↓
  [Self-Play]
      ↓
Training Example: (state, improved_policy, game_outcome)
```

### Training Step

```
Training Examples: [(s₁,π₁,z₁), (s₂,π₂,z₂), ...]
      ↓
  [DataLoader]
      ↓
Batch: (states, target_policies, target_values)
      ↓
  [Neural Net]
      ↓
Predictions: (pred_policies, pred_values)
      ↓
  [Loss Function]
      ↓
L = CrossEntropy(pred_policy, target_policy) + 
    MSE(pred_value, target_value)
      ↓
  [Backprop]
      ↓
Updated Network Weights
```

## File Responsibilities

| File | Purpose | Key Classes/Functions |
|------|---------|----------------------|
| `chess_encoder.py` | Board representation | `ChessEncoder` |
| `neural_network.py` | Network architecture | `AlphaZeroNet`, `PolicyHead`, `ValueHead` |
| `mcts.py` | Tree search | `MCTS`, `MCTSNode` |
| `self_play.py` | Game generation | `SelfPlayWorker`, `SelfPlayGame` |
| `trainer.py` | Training loop | `AlphaZeroTrainer`, `AlphaZeroTrainingPipeline` |
| `train.py` | CLI training | `main()` |
| `play.py` | Human vs AI | `main()` |
| `config.py` | Configuration | `Config`, `AlphaZeroConfig` |

## Key Design Decisions

### Board Encoding (21 planes)
- **Piece positions (12)**: 6 piece types × 2 colors
- **Repetitions (2)**: Detect draws
- **Metadata (7)**: Turn, castling, progress, en passant

### Move Encoding (4672 actions)
- Simplified from AlphaZero's full action space
- Base: from_square × 64 + to_square = 4096
- Promotions: +576 (underpromotions)
- Trade-off: Simpler implementation vs. slight accuracy loss

### Neural Network
- **Residual architecture**: Better gradient flow
- **Batch normalization**: Training stability
- **Dual heads**: Separate policy and value learning
- **ReLU activation**: Standard for vision-like tasks
- **Tanh on value**: Bounds output to [-1, 1]

### MCTS Parameters
- **c_puct = 1.0**: Balance exploration/exploitation
- **Temperature schedule**: 
  - High early (exploration)
  - Low late (exploitation)
- **Simulations**: More = stronger but slower

### Training Strategy
- **Self-play**: Network learns from itself
- **Policy target**: MCTS search probabilities (not raw NN)
- **Value target**: Actual game outcome
- **Iterative improvement**: Each iteration uses better network

## Performance Characteristics

### Computational Complexity

**Neural Network Forward Pass**
- Input: 21 × 8 × 8 = 1,344 values
- ResBlock (256 channels): ~3.7M operations each
- Total: ~70M FLOPs for 19 blocks

**MCTS Simulation**
- 800 simulations × 1 NN forward pass = 800 NN calls
- Tree operations: O(simulations × avg_depth)

**Self-Play Game**
- ~40 moves average
- 800 MCTS sims/move
- 32,000 NN forward passes per game

**Training Iteration**
- 25,000 games → ~30M training examples
- 10 epochs × 30M / batch_size batches
- ~750k training steps per iteration

### Memory Requirements

**Model Size**
- 19 ResBlocks × 256 channels: ~40M parameters
- FP32: ~160 MB
- FP16: ~80 MB

**Training Batch**
- Batch size 4096
- Input: 4096 × 21 × 8 × 8 × 4 bytes = ~22 MB
- Gradients: ~160 MB
- Activations: ~500 MB
- Total: ~700 MB per batch

## AlphaZero vs This Implementation

| Aspect | AlphaZero | This Implementation |
|--------|-----------|---------------------|
| Network | 19 blocks, 256 ch | 10 blocks, 128 ch (default) |
| Games/iter | 25,000 | 25-100 (configurable) |
| MCTS sims | 800 | 200 (default) |
| Batch size | 4,096 | 128 (default) |
| Hardware | 5000 TPUs | 1 GPU/CPU |
| Training time | Days | Hours |
| Action space | 4,672 (full) | 4,672 (simplified) |

## Usage Patterns

### Quick Test
```python
from neural_network import create_alphazero_net
from config import QuickTestConfig

net = create_alphazero_net(
    num_residual_blocks=QuickTestConfig.NUM_RESIDUAL_BLOCKS,
    num_channels=QuickTestConfig.NUM_CHANNELS
)
```

### Production Training
```python
from trainer import AlphaZeroTrainingPipeline
from config import AlphaZeroConfig

pipeline = AlphaZeroTrainingPipeline(net, device='cuda')
pipeline.run_training_loop(
    num_iterations=AlphaZeroConfig.NUM_ITERATIONS,
    games_per_iteration=AlphaZeroConfig.GAMES_PER_ITERATION,
    mcts_simulations=AlphaZeroConfig.MCTS_SIMULATIONS
)
```

### Inference
```python
from mcts import MCTS
from chess_encoder import ChessEncoder
import chess

board = chess.Board()
encoder = ChessEncoder()
mcts = MCTS(net, encoder, num_simulations=400)

move = mcts.get_move(board)
```

## Extension Points

### Custom Encodings
Modify `ChessEncoder.encode_board()` to add:
- Move history planes
- Piece mobility
- Threat maps
- Opening book flags

### Network Architectures
Experiment with:
- Attention mechanisms
- Squeeze-and-excitation blocks
- MobileNet-style architectures
- Mixed precision training

### MCTS Variants
- Virtual loss for parallel search
- Progressive widening
- Adaptive temperature
- Transposition tables

### Training Enhancements
- Prioritized experience replay
- Curriculum learning
- Auxiliary task learning
- Knowledge distillation

