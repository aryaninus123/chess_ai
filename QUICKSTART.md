# Quick Start Guide

Get up and running with AlphaZero Chess AI in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Run Example Script

See the system in action:

```bash
python example.py
```

This will demonstrate:
- Neural network predictions
- MCTS search
- Model saving/loading
- Optionally: a quick training iteration

## Step 3: Train Your First Model

Quick test (5-10 minutes on CPU):

```bash
python train.py \
    --num-residual-blocks 5 \
    --num-channels 64 \
    --iterations 3 \
    --games-per-iteration 10 \
    --mcts-simulations 50
```

## Step 4: Play Against Your Model

```bash
python play.py --checkpoint checkpoints/checkpoint_iter_3.pt --mcts-simulations 100
```

## What's Next?

### For Better Performance
Train longer with more resources:

```bash
python train.py \
    --num-residual-blocks 10 \
    --num-channels 128 \
    --iterations 20 \
    --games-per-iteration 100 \
    --mcts-simulations 200 \
    --device cuda
```

### Understanding the Code

1. **`chess_encoder.py`**: How chess boards become neural network input
2. **`neural_network.py`**: The AlphaZero architecture (policy + value heads)
3. **`mcts.py`**: Monte Carlo Tree Search algorithm
4. **`self_play.py`**: How the AI plays itself to learn
5. **`trainer.py`**: Training loop and optimization
6. **`train.py`**: Main training script
7. **`play.py`**: Human vs AI interface

### Key Concepts

**Neural Network**
- Input: 21 × 8 × 8 board representation
- Output: Move probabilities + position value

**MCTS**
- Explores game tree using neural network guidance
- Balances exploration vs exploitation
- Returns improved move probabilities

**Self-Play**
- AI plays itself repeatedly
- Stores (position, move probabilities, game outcome)
- Network learns from this data

**Training Loop**
```
1. Generate games (self-play with MCTS)
   ↓
2. Train network on game data
   ↓
3. Repeat → Network gets stronger
```

### Monitoring Training

Watch training progress in TensorBoard:

```bash
tensorboard --logdir runs/
```

Then open http://localhost:6006 in your browser.

### Tips

1. **Start Small**: Use small networks first to verify everything works
2. **GPU Acceleration**: Use `--device cuda` if you have a GPU
3. **Save Checkpoints**: Models are saved automatically in `checkpoints/`
4. **Resume Training**: Use `--resume checkpoints/checkpoint_iter_5.pt`

### Common Issues

**Out of Memory**
- Reduce `--batch-size`
- Reduce `--num-channels` or `--num-residual-blocks`

**Training Too Slow**
- Reduce `--mcts-simulations`
- Reduce `--games-per-iteration`
- Use GPU with `--device cuda`

**Model Not Improving**
- Train for more iterations
- Increase `--games-per-iteration`
- Use more MCTS simulations

### Hardware Requirements

| Configuration | Hardware | Time per Iteration |
|--------------|----------|-------------------|
| Quick Test | CPU | ~10 minutes |
| Medium | GPU (8GB) | ~1 hour |
| Full AlphaZero | Multi-GPU/TPU | Days |

### Expected Results

After 10-20 iterations with decent settings:
- ✓ Understands basic chess rules
- ✓ Makes legal moves
- ✓ Captures hanging pieces
- ✗ Won't beat experienced players yet

After 50+ iterations with good resources:
- ✓ Decent tactical awareness
- ✓ Some positional understanding
- ✓ Can beat casual players

For strong play (2000+ Elo):
- Need 100+ iterations
- Large network (19 blocks, 256 channels)
- Thousands of games per iteration
- Significant compute resources

### Resources

- Full documentation: See `README.md`
- Code examples: Run `python example.py`
- AlphaZero paper: https://arxiv.org/abs/1712.01815

## Need Help?

1. Check `README.md` for detailed documentation
2. Review `example.py` for usage patterns
3. Examine `config.py` for preset configurations

Happy training! 🎉

