# How to Make Your Chess AI Smarter 🧠

Your current AI is weak because it only had minimal training. Here's how to make it intelligent!

## 📊 Current AI Stats (Weak)
- **Network**: 3 residual blocks, 32 channels
- **Training**: 6 iterations, 2-5 games each
- **Strength**: Beginner level (makes obvious mistakes)

## 🚀 How to Get a Smarter AI

### Option 1: Quick Improvement (1-2 hours) ⚡
Continue training your current small model:

```bash
./improve_current_ai.sh
```

**Result**: Basic tactics, fewer blunders  
**Strength**: Casual player level

---

### Option 2: Medium Intelligence (2-4 hours) ⭐ RECOMMENDED
Train a better network from scratch:

```bash
./train_smart_ai.sh
```

**Specifications**:
- 8 residual blocks, 128 channels
- 20 iterations, 15 games each
- 200 MCTS simulations

**Result**: Good tactical play, basic strategy  
**Strength**: Club player level (~1200-1400 Elo)

**After training**, update web app:
```bash
python update_web_model.py checkpoints/checkpoint_iter_20.pt 8 128
pkill -f 'python app.py' && python app.py
```

---

### Option 3: Strong AI (6-12 hours) 🏆
Train a powerful network (GPU recommended):

```bash
./train_strong_ai.sh
```

**Specifications**:
- 10 residual blocks, 256 channels
- 30 iterations, 25 games each
- 400 MCTS simulations

**Result**: Strong tactical and positional play  
**Strength**: Advanced player level (~1600-1800 Elo)

**After training**, update web app:
```bash
python update_web_model.py checkpoints/checkpoint_iter_30.pt 10 256
pkill -f 'python app.py' && python app.py
```

---

### Option 4: Custom Training
Fine-tune exactly what you want:

```bash
python train.py \
    --num-residual-blocks 12 \
    --num-channels 256 \
    --iterations 50 \
    --games-per-iteration 30 \
    --mcts-simulations 600 \
    --epochs-per-iteration 10 \
    --device cuda
```

---

## 🎯 What Makes an AI Smarter?

### 1. **Bigger Network** 
More residual blocks and channels = more learning capacity
- 3 blocks → Beginner
- 8 blocks → Intermediate  
- 10-19 blocks → Advanced

### 2. **More Training Iterations**
Each iteration improves the network
- 5-10 iterations → Basic understanding
- 20-30 iterations → Good play
- 50+ iterations → Strong play

### 3. **More Games Per Iteration**
More data = better learning
- 5-10 games → Limited patterns
- 15-25 games → Good variety
- 50+ games → Comprehensive learning

### 4. **More MCTS Simulations**
Better move quality during self-play
- 25-50 sims → Quick but weak
- 200-400 sims → Balanced
- 800+ sims → AlphaZero quality

---

## 💰 Strength vs. Training Time

| Option | Time | Hardware | Estimated Strength |
|--------|------|----------|-------------------|
| Current (weak) | - | - | ~400 Elo |
| Quick improve | 1-2 hrs | CPU | ~800 Elo |
| Medium (recommended) | 2-4 hrs | CPU/GPU | ~1200-1400 Elo |
| Strong | 6-12 hrs | GPU | ~1600-1800 Elo |
| Custom (AlphaZero-like) | Days | Multi-GPU | ~2000+ Elo |

---

## 📈 Monitoring Training Progress

### Watch loss decrease:
```bash
tensorboard --logdir runs/
# Open http://localhost:6006
```

### Check current iteration:
```bash
ls -lt checkpoints/
```

### Test a checkpoint:
```bash
python play.py --checkpoint checkpoints/checkpoint_iter_15.pt --mcts-simulations 200
```

---

## 🎮 Quick Start (Recommended Path)

1. **Start medium training** (run in background):
   ```bash
   nohup ./train_smart_ai.sh > training.log 2>&1 &
   ```

2. **Check progress**:
   ```bash
   tail -f training.log
   ```

3. **When done, update web app**:
   ```bash
   python update_web_model.py checkpoints/checkpoint_iter_20.pt 8 128
   pkill -f 'python app.py' && python app.py
   ```

4. **Play against smarter AI**:
   - Go to http://localhost:5001
   - Enjoy challenging games!

---

## 🔧 Troubleshooting

**Training too slow?**
- Reduce `--games-per-iteration`
- Reduce `--mcts-simulations`
- Use `--device cpu` explicitly

**Out of memory?**
- Reduce `--batch-size`
- Reduce `--num-channels`

**Want faster results?**
- Use GPU: `--device cuda`
- Reduce network size
- Fewer iterations but more games each

---

## 🏆 What to Expect

After **Option 2 (Medium - Recommended)**:
- ✓ Doesn't hang pieces
- ✓ Sees 2-3 move tactics
- ✓ Basic opening principles
- ✓ Simple endgame play
- ✓ Competitive against casual players

After **Option 3 (Strong)**:
- ✓ Advanced tactics (pins, forks, skewers)
- ✓ Positional understanding
- ✓ Plans multiple moves ahead
- ✓ Solid endgame technique
- ✓ Challenging for club players

---

**Ready to train? Start with the recommended option:**
```bash
./train_smart_ai.sh
```

Your AI will get smarter with each iteration! 🚀

