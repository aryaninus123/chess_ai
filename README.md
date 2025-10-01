# AlphaZero Chess AI

A PyTorch implementation of DeepMind's AlphaZero algorithm for chess. This project recreates AlphaZero's neural network architecture with dual heads (policy and value) and uses Monte Carlo Tree Search (MCTS) for move selection and self-play training.

## 🏗️ Architecture

### Neural Network
- **Shared Residual Tower**: Configurable number of residual blocks (default: 10, AlphaZero used 19)
- **Policy Head**: Outputs move probabilities for all possible moves (~4672 actions)
- **Value Head**: Outputs position evaluation in range [-1, 1]

### Key Components
1. **Chess Encoder** (`chess_encoder.py`): Converts chess positions into 21-plane tensor representation
2. **Neural Network** (`neural_network.py`): ResNet-style architecture with policy and value heads
3. **MCTS** (`mcts.py`): Monte Carlo Tree Search guided by neural network
4. **Self-Play** (`self_play.py`): Generates training data through self-play games
5. **Trainer** (`trainer.py`): Training infrastructure with data pipeline
6. **Scripts**: `train.py` for training, `play.py` for playing against the AI

## 📋 Requirements

```bash
pip install -r requirements.txt
```

Dependencies:
- PyTorch >= 2.0.0
- python-chess >= 1.999
- numpy >= 1.24.0
- tqdm >= 4.65.0
- tensorboard >= 2.13.0

## 🚀 Quick Start

### 1. Training the Model

Basic training with default parameters (fast, for testing):
```bash
python train.py --iterations 5 --games-per-iteration 25 --mcts-simulations 200
```

Full-scale training (closer to AlphaZero, requires significant compute):
```bash
python train.py \
    --num-residual-blocks 19 \
    --num-channels 256 \
    --iterations 100 \
    --games-per-iteration 1000 \
    --mcts-simulations 800 \
    --epochs-per-iteration 10 \
    --device cuda
```

### 2. Playing Against the AI

After training, play against your model:
```bash
python play.py --checkpoint checkpoints/checkpoint_iter_5.pt --mcts-simulations 400 --play-as white
```

## 📊 Training Parameters

### Model Architecture
- `--num-residual-blocks`: Number of residual blocks (default: 10)
  - AlphaZero used 19 for chess
  - More blocks = stronger but slower
  
- `--num-channels`: Channels in residual blocks (default: 128)
  - AlphaZero used 256
  - More channels = more parameters

### Training Configuration
- `--iterations`: Number of training iterations (default: 10)
  - Each iteration: self-play → training
  - AlphaZero trained for 100+ iterations

- `--games-per-iteration`: Self-play games per iteration (default: 25)
  - AlphaZero used 25,000 games
  - More games = better data diversity

- `--mcts-simulations`: MCTS simulations per move (default: 200)
  - AlphaZero used 800
  - More simulations = stronger play but slower

- `--epochs-per-iteration`: Training epochs per iteration (default: 5)
  - How many times to train on each batch of self-play data

- `--batch-size`: Training batch size (default: 128)

### System
- `--device`: cpu, cuda, or auto (default: auto)
- `--checkpoint-dir`: Directory for saving checkpoints (default: checkpoints)
- `--resume`: Resume training from checkpoint

## 🎮 Playing Against the AI

```bash
python play.py --checkpoint checkpoints/checkpoint_iter_10.pt --play-as white
```

Options:
- `--checkpoint`: Path to trained model checkpoint (required)
- `--mcts-simulations`: Number of simulations for AI (default: 400)
- `--play-as`: white or black (default: white)
- `--device`: cpu, cuda, or auto

### Game Controls
- Enter moves in UCI notation: `e2e4`, `g1f3`, etc.
- For promotions: `e7e8q` (promote to queen)
- Type `quit` to exit

## 📁 Project Structure

```
chess_ai/
├── chess_encoder.py      # Board state → neural network input
├── neural_network.py     # AlphaZero network architecture
├── mcts.py              # Monte Carlo Tree Search
├── self_play.py         # Self-play game generation
├── trainer.py           # Training infrastructure
├── train.py             # Main training script
├── play.py              # Play against the AI
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## 🧠 How It Works

### 1. Board Representation
The board is encoded as a 21×8×8 tensor:
- Planes 0-11: Piece positions (6 types × 2 colors)
- Planes 12-13: Repetition detection (1-fold, 2-fold)
- Plane 14: Current player color
- Planes 15-18: Castling rights
- Plane 19: No-progress count (fifty-move rule)
- Plane 20: En passant square

### 2. Neural Network
```
Input (21×8×8)
    ↓
Initial Conv Block
    ↓
Residual Blocks (×N)
    ↓
    ├─→ Policy Head → Move Probabilities (4672)
    └─→ Value Head → Position Evaluation [-1, 1]
```

### 3. MCTS Algorithm
1. **Selection**: Traverse tree using UCB formula
2. **Expansion**: Add new node, get policy & value from network
3. **Backup**: Propagate value up the tree
4. Repeat for N simulations
5. Return move probabilities based on visit counts

### 4. Training Loop
```
For each iteration:
    1. Generate self-play games using current network + MCTS
    2. Collect training data: (state, policy_target, value_target)
    3. Train network to predict:
       - Policy: match MCTS move probabilities
       - Value: match actual game outcome
    4. Save checkpoint
```

## 💡 Tips for Training

### Quick Testing (CPU, minutes)
```bash
python train.py --num-residual-blocks 5 --num-channels 64 --iterations 3 --games-per-iteration 10 --mcts-simulations 50
```

### Medium Training (GPU, hours)
```bash
python train.py --num-residual-blocks 10 --num-channels 128 --iterations 20 --games-per-iteration 100 --mcts-simulations 200 --device cuda
```

### Production Training (Multi-GPU, days)
Requires distributed training setup (not included in this basic implementation). AlphaZero specifications:
- 5000 TPUs for self-play
- 64 TPUs for training
- 700,000 training steps
- 44 million games

## 📈 Monitoring Training

TensorBoard logs are automatically saved:
```bash
tensorboard --logdir runs/
```

Checkpoints include:
- Model weights
- Optimizer state
- Training metrics
- Self-play game data

## 🔧 Customization

### Modify Network Architecture
Edit `neural_network.py` to change:
- Number of residual blocks
- Number of channels
- Policy/value head architecture

### Adjust MCTS Parameters
Edit `mcts.py` constants:
- `c_puct`: Exploration constant (default: 1.0)
- Temperature scheduling
- Dirichlet noise for exploration

### Training Configuration
Create a config file or modify default args in `train.py`

## 📚 References

- [AlphaZero Paper](https://arxiv.org/abs/1712.01815): "Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm"
- [AlphaGo Zero Paper](https://www.nature.com/articles/nature24270): Original self-play approach
- [python-chess](https://python-chess.readthedocs.io/): Chess library used for move generation

## ⚠️ Limitations

This is an educational implementation with simplifications:
- Simplified move encoding (4672 vs AlphaZero's full action space)
- No distributed training
- Limited computational resources
- Smaller default network (10 blocks vs 19)

For competitive chess AI, you would need:
- Weeks of GPU/TPU training
- Larger networks (19-40 residual blocks)
- More self-play games (millions)
- Distributed infrastructure

## 🎯 Future Improvements

- [ ] Distributed self-play across multiple workers
- [ ] More sophisticated move encoding
- [ ] Opening book integration
- [ ] Evaluation against Stockfish
- [ ] Position augmentation (symmetries)
- [ ] Mixed precision training
- [ ] Model ensembling

## 📝 License

This is an educational project for learning about AlphaZero and reinforcement learning.

## 🙏 Acknowledgments

Inspired by DeepMind's AlphaZero and the broader reinforcement learning community.

