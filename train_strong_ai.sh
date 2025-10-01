#!/bin/bash
# Train a very strong chess AI (requires GPU recommended)

echo "Starting training of STRONG chess AI..."
echo "This will take 6-12 hours. GPU highly recommended!"
echo ""

python train.py \
    --num-residual-blocks 10 \
    --num-channels 256 \
    --iterations 30 \
    --games-per-iteration 25 \
    --mcts-simulations 400 \
    --epochs-per-iteration 8 \
    --batch-size 256 \
    --device auto

echo ""
echo "Training complete! Model saved to checkpoints/"
