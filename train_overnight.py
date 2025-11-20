"""
OVERNIGHT TRAINING - Maximum improvement while you sleep!
This will run for several hours and make your AI MUCH smarter.
"""

import torch
import os
import time
from datetime import datetime
from neural_network import AlphaZeroNet
from chess_encoder import ChessEncoder
from supervised_trainer import download_sample_master_games, train_supervised
from stockfish_trainer import play_against_stockfish, get_stockfish_engine
from trainer import AlphaZeroTrainer
import numpy as np


def log_progress(message, log_file="training_log.txt"):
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
    log_progress("🌙 OVERNIGHT TRAINING STARTED 🌙")
    log_progress("="*70)
    log_progress(f"Device: {device}")
    log_progress("This will run for several hours. Go get some sleep! 💤")
    log_progress("="*70)
    
    # Configuration - optimized for overnight training
    num_residual_blocks = 10
    num_channels = 128
    checkpoint_dir = 'checkpoints'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Initialize
    network = AlphaZeroNet(num_residual_blocks, num_channels)
    encoder = ChessEncoder()
    
    # Check Stockfish
    log_progress("\n" + "="*70)
    log_progress("CHECKING STOCKFISH...")
    log_progress("="*70)
    engine = get_stockfish_engine()
    if engine is None:
        log_progress("ERROR: Stockfish not found!")
        return
    log_progress("✓ Stockfish is ready!")
    
    # ==========================================
    # PHASE 1: Supervised Learning (Extended)
    # ==========================================
    log_progress("\n" + "="*70)
    log_progress("PHASE 1: SUPERVISED LEARNING (EXTENDED)")
    log_progress("="*70)
    log_progress("Learning from world champion games...")
    
    pgn_file = download_sample_master_games()
    network = train_supervised(
        network, 
        pgn_file, 
        epochs=50,  # More epochs for overnight training!
        batch_size=32,
        lr=0.001,
        device=device
    )
    
    # Save Phase 1
    phase1_checkpoint = os.path.join(checkpoint_dir, 'overnight_phase1_supervised.pt')
    network.save(phase1_checkpoint)
    log_progress(f"✓ Phase 1 complete! Saved to {phase1_checkpoint}")
    
    elapsed = (time.time() - start_time) / 60
    log_progress(f"Time elapsed: {elapsed:.1f} minutes")
    
    # ==========================================
    # PHASE 2: Stockfish Training (Extended)
    # ==========================================
    log_progress("\n" + "="*70)
    log_progress("PHASE 2: TRAINING AGAINST STOCKFISH (50 GAMES)")
    log_progress("="*70)
    log_progress("Playing many games against Stockfish to learn tactics...")
    
    # Play MORE games against Stockfish
    stockfish_training_data = []
    num_stockfish_games = 50  # 5x more games!
    ai_wins = 0
    stockfish_wins = 0
    draws = 0
    
    log_progress(f"\nPlaying {num_stockfish_games} games against Stockfish...")
    log_progress("This is the most important phase - learning from a master!")
    
    for i in range(num_stockfish_games):
        ai_plays_white = (i % 2 == 0)
        color = "White" if ai_plays_white else "Black"
        
        if i % 5 == 0:  # Log every 5 games
            log_progress(f"  Game {i+1}/{num_stockfish_games} (AI plays {color})...")
        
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
            if (i + 1) % 10 == 0:
                log_progress(f"    Progress: AI {ai_wins} - Stockfish {stockfish_wins} - Draws {draws}")
                
        except Exception as e:
            log_progress(f"    Error in game {i+1}: {e}")
            continue
    
    log_progress(f"\n✓ Completed {num_stockfish_games} games!")
    log_progress(f"Final Score: AI {ai_wins} - Stockfish {stockfish_wins} - Draws {draws}")
    log_progress(f"Generated {len(stockfish_training_data)} training examples")
    
    elapsed = (time.time() - start_time) / 60
    log_progress(f"Time elapsed: {elapsed:.1f} minutes")
    
    # Train on Stockfish data
    if stockfish_training_data:
        log_progress("\nTraining on Stockfish data...")
        log_progress(f"Training on {len(stockfish_training_data)} positions...")
        
        # Convert move indices to policy distributions (one-hot vectors)
        converted_data = []
        for state, move_idx, value in stockfish_training_data:
            # Create one-hot policy distribution
            policy = np.zeros(4672)  # Total possible moves in chess encoding
            policy[move_idx] = 1.0
            converted_data.append((state, policy, value))
        
        trainer = AlphaZeroTrainer(network, learning_rate=0.001, device=device)
        trainer.train(converted_data, epochs=20, batch_size=64)  # More epochs!
    
    # Save Phase 2
    phase2_checkpoint = os.path.join(checkpoint_dir, 'overnight_phase2_stockfish.pt')
    network.save(phase2_checkpoint)
    log_progress(f"\n✓ Phase 2 complete! Saved to {phase2_checkpoint}")
    
    elapsed = (time.time() - start_time) / 60
    log_progress(f"Time elapsed: {elapsed:.1f} minutes")
    
    # ==========================================
    # PHASE 3: Additional Training Pass
    # ==========================================
    log_progress("\n" + "="*70)
    log_progress("PHASE 3: ADDITIONAL REFINEMENT PASS")
    log_progress("="*70)
    log_progress("One more training pass to solidify learning...")
    
    if stockfish_training_data and converted_data:
        trainer = AlphaZeroTrainer(network, learning_rate=0.0005, device=device)  # Lower LR for refinement
        trainer.train(converted_data, epochs=10, batch_size=64)
    
    # Save final model
    final_checkpoint = os.path.join(checkpoint_dir, 'overnight_FINAL.pt')
    network.save(final_checkpoint)
    log_progress(f"✓ Phase 3 complete! Saved to {final_checkpoint}")
    
    # ==========================================
    # SUMMARY
    # ==========================================
    total_time = (time.time() - start_time) / 60
    log_progress("\n" + "="*70)
    log_progress("🎉 OVERNIGHT TRAINING COMPLETE! 🎉")
    log_progress("="*70)
    log_progress(f"\nTotal training time: {total_time:.1f} minutes ({total_time/60:.1f} hours)")
    log_progress(f"\nTraining Summary:")
    log_progress(f"  ✓ Phase 1: Supervised learning (50 epochs)")
    log_progress(f"  ✓ Phase 2: {num_stockfish_games} games vs Stockfish")
    log_progress(f"  ✓ Phase 3: Additional refinement")
    log_progress(f"\nStockfish Game Results:")
    log_progress(f"  AI Wins: {ai_wins}")
    log_progress(f"  Stockfish Wins: {stockfish_wins}")
    log_progress(f"  Draws: {draws}")
    log_progress(f"  Win Rate: {ai_wins/(num_stockfish_games)*100:.1f}%")
    log_progress(f"\nFinal model saved to:")
    log_progress(f"  {final_checkpoint}")
    log_progress(f"\nTo play against your trained AI:")
    log_progress(f"  python update_web_model.py --checkpoint {final_checkpoint}")
    log_progress(f"  Then start the web server: python app.py")
    log_progress("="*70)
    log_progress("\n🌅 Good morning! Your AI is now much smarter! 🌅\n")


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        log_progress("\n\n⚠️ Training interrupted by user")
    except Exception as e:
        log_progress(f"\n\n❌ Error during training: {e}")
        import traceback
        log_progress(traceback.format_exc())

