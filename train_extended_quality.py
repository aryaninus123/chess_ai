"""
EXTENDED QUALITY TRAINING
Focus on quality over quantity - deep learning from master games.
This will run for 3-5 hours and make your AI significantly smarter.
"""

import torch
import os
import time
from datetime import datetime
from neural_network import AlphaZeroNet
from chess_encoder import ChessEncoder
from supervised_trainer import train_supervised
from stockfish_trainer import play_against_stockfish, get_stockfish_engine
from trainer import AlphaZeroTrainer
import numpy as np


def log_progress(message, log_file="extended_training_log.txt"):
    """Log progress to both console and file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_msg = f"[{timestamp}] {message}"
    print(log_msg)
    with open(log_file, 'a') as f:
        f.write(log_msg + '\n')


def main():
    start_time = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    log_progress("="*70)
    log_progress("🎯 EXTENDED QUALITY TRAINING STARTED 🎯")
    log_progress("="*70)
    log_progress(f"Device: {device}")
    log_progress("Strategy: Quality over Quantity")
    log_progress("Expected Duration: 3-5 hours")
    log_progress("="*70)
    
    # Configuration - optimized for quality training
    num_residual_blocks = 10
    num_channels = 128
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Initialize
    network = AlphaZeroNet(num_residual_blocks, num_channels)
    encoder = ChessEncoder()
    
    # Check Stockfish
    log_progress("\nChecking Stockfish availability...")
    engine = get_stockfish_engine()
    if engine is None:
        log_progress("ERROR: Stockfish not found!")
        return
    log_progress("✓ Stockfish is ready!")
    
    # ==========================================
    # PHASE 1: DEEP Supervised Learning
    # ==========================================
    log_progress("\n" + "="*70)
    log_progress("PHASE 1: DEEP SUPERVISED LEARNING")
    log_progress("="*70)
    log_progress("Learning deeply from master games...")
    log_progress("200 epochs - each game will be learned thoroughly")
    
    pgn_file = 'master_games_1000.pgn'
    if not os.path.exists(pgn_file):
        log_progress(f"ERROR: {pgn_file} not found!")
        return
    
    network = train_supervised(
        network, 
        pgn_file, 
        epochs=200,  # Deep learning!
        batch_size=32,
        lr=0.001,
        device=device
    )
    
    # Save Phase 1
    phase1_checkpoint = os.path.join(checkpoint_dir, 'extended_phase1_supervised.pt')
    network.save(phase1_checkpoint)
    elapsed = (time.time() - start_time) / 60
    log_progress(f"✓ Phase 1 complete! Time: {elapsed:.1f} minutes")
    log_progress(f"✓ Saved to: {phase1_checkpoint}")
    
    # ==========================================
    # PHASE 2: Extended Stockfish Training
    # ==========================================
    log_progress("\n" + "="*70)
    log_progress("PHASE 2: EXTENDED STOCKFISH TRAINING")
    log_progress("="*70)
    log_progress("Playing 200 games against Stockfish...")
    log_progress("Learning tactics, strategy, and positional play")
    
    stockfish_training_data = []
    num_stockfish_games = 200  # More games!
    ai_wins = 0
    stockfish_wins = 0
    draws = 0
    
    for i in range(num_stockfish_games):
        ai_plays_white = (i % 2 == 0)
        
        if i % 10 == 0:
            log_progress(f"  Game {i+1}/{num_stockfish_games}...")
        
        try:
            training_examples, game_result = play_against_stockfish(
                network, encoder, 
                stockfish_depth=12,  # IM level
                ai_plays_white=ai_plays_white
            )
            stockfish_training_data.extend(training_examples)
            
            # Track results
            if game_result == "1-0":
                if ai_plays_white:
                    ai_wins += 1
                else:
                    stockfish_wins += 1
            elif game_result == "0-1":
                if ai_plays_white:
                    stockfish_wins += 1
                else:
                    ai_wins += 1
            else:
                draws += 1
            
            # Log progress periodically
            if (i + 1) % 20 == 0:
                log_progress(f"    Progress: AI {ai_wins} - Stockfish {stockfish_wins} - Draws {draws}")
                log_progress(f"    Training examples so far: {len(stockfish_training_data)}")
                
        except Exception as e:
            log_progress(f"    Error in game {i+1}: {e}")
            continue
    
    log_progress(f"\n✓ Completed {num_stockfish_games} games!")
    log_progress(f"Final Score: AI {ai_wins} - Stockfish {stockfish_wins} - Draws {draws}")
    log_progress(f"Generated {len(stockfish_training_data)} training examples")
    
    elapsed = (time.time() - start_time) / 60
    log_progress(f"Time elapsed: {elapsed:.1f} minutes")
    
    # Train on Stockfish data with MULTIPLE passes
    if stockfish_training_data:
        log_progress("\nTraining on Stockfish data (multiple passes)...")
        
        # Convert move indices to policy distributions
        converted_data = []
        for state, move_idx, value in stockfish_training_data:
            policy = np.zeros(4672)
            policy[move_idx] = 1.0
            converted_data.append((state, policy, value))
        
        log_progress(f"Training on {len(converted_data)} positions...")
        
        # First pass - normal learning rate
        log_progress("\n  Pass 1: Normal learning rate (0.001)")
        trainer = AlphaZeroTrainer(network, learning_rate=0.001, device=device)
        trainer.train(converted_data, epochs=30, batch_size=64)
        
        # Second pass - lower learning rate for refinement
        log_progress("\n  Pass 2: Refinement (0.0005)")
        trainer = AlphaZeroTrainer(network, learning_rate=0.0005, device=device)
        trainer.train(converted_data, epochs=20, batch_size=64)
        
        # Third pass - very low learning rate for fine-tuning
        log_progress("\n  Pass 3: Fine-tuning (0.0001)")
        trainer = AlphaZeroTrainer(network, learning_rate=0.0001, device=device)
        trainer.train(converted_data, epochs=10, batch_size=64)
    
    # Save Phase 2
    phase2_checkpoint = os.path.join(checkpoint_dir, 'extended_phase2_stockfish.pt')
    network.save(phase2_checkpoint)
    elapsed = (time.time() - start_time) / 60
    log_progress(f"\n✓ Phase 2 complete! Time: {elapsed:.1f} minutes")
    log_progress(f"✓ Saved to: {phase2_checkpoint}")
    
    # ==========================================
    # PHASE 3: Final Refinement
    # ==========================================
    log_progress("\n" + "="*70)
    log_progress("PHASE 3: FINAL REFINEMENT")
    log_progress("="*70)
    log_progress("Final training pass to consolidate all learning...")
    
    if stockfish_training_data and converted_data:
        trainer = AlphaZeroTrainer(network, learning_rate=0.00005, device=device)
        trainer.train(converted_data, epochs=10, batch_size=64)
    
    # Save final model
    final_checkpoint = os.path.join(checkpoint_dir, 'extended_FINAL.pt')
    network.save(final_checkpoint)
    log_progress(f"✓ Phase 3 complete!")
    log_progress(f"✓ Saved to: {final_checkpoint}")
    
    # ==========================================
    # SUMMARY
    # ==========================================
    total_time = (time.time() - start_time) / 60
    log_progress("\n" + "="*70)
    log_progress("🎉 EXTENDED QUALITY TRAINING COMPLETE! 🎉")
    log_progress("="*70)
    log_progress(f"\nTotal training time: {total_time:.1f} minutes ({total_time/60:.1f} hours)")
    log_progress(f"\nTraining Summary:")
    log_progress(f"  ✓ Phase 1: Deep supervised learning (200 epochs)")
    log_progress(f"  ✓ Phase 2: {num_stockfish_games} games vs Stockfish + 3 training passes")
    log_progress(f"  ✓ Phase 3: Final refinement")
    log_progress(f"\nStockfish Game Results:")
    log_progress(f"  AI Wins: {ai_wins}")
    log_progress(f"  Stockfish Wins: {stockfish_wins}")
    log_progress(f"  Draws: {draws}")
    if num_stockfish_games > 0:
        win_rate = (ai_wins / num_stockfish_games) * 100
        log_progress(f"  Win Rate: {win_rate:.1f}%")
    log_progress(f"\nFinal model saved to:")
    log_progress(f"  {final_checkpoint}")
    log_progress(f"\nTo play against your trained AI:")
    log_progress(f"  python update_web_model.py {final_checkpoint} 10 128")
    log_progress(f"  python app.py")
    log_progress("="*70)
    log_progress("\n🎯 Your AI is now MUCH smarter from quality training! 🎯\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log_progress("\n\n⚠️ Training interrupted by user")
    except Exception as e:
        log_progress(f"\n\n❌ Error during training: {e}")
        import traceback
        log_progress(traceback.format_exc())


