#!/bin/bash
# Train a smarter chess AI

echo "Starting training of intelligent chess AI..."
echo "This will take 2-4 hours. You can stop anytime with Ctrl+C"
echo ""

python train.py \
    --num-residual-blocks 8 \
    --num-channels 128 \
    --iterations 20 \
    --games-per-iteration 15 \
    --mcts-simulations 200 \
    --epochs-per-iteration 5 \
    --batch-size 128

echo ""
echo "Training complete! Model saved to checkpoints/"
