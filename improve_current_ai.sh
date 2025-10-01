#!/bin/bash
# Continue training your existing AI to make it smarter

echo "Improving your current AI..."
echo "This will take about 1-2 hours"
echo ""

python train.py \
    --resume checkpoints/checkpoint_iter_5.pt \
    --num-residual-blocks 3 \
    --num-channels 32 \
    --iterations 15 \
    --games-per-iteration 10 \
    --mcts-simulations 100 \
    --epochs-per-iteration 3

echo ""
echo "Training complete! Your AI is now smarter!"
