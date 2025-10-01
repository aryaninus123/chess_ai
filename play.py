"""
Play against the trained AlphaZero chess AI.
"""

import argparse
import chess
import torch
from neural_network import AlphaZeroNet
from mcts import MCTS
from chess_encoder import ChessEncoder


def print_board(board):
    """Pretty print the chess board."""
    print("\n  a b c d e f g h")
    print("  ---------------")
    for i in range(7, -1, -1):
        row = f"{i+1}|"
        for j in range(8):
            piece = board.piece_at(i * 8 + j)
            if piece:
                row += piece.symbol() + " "
            else:
                row += ". "
        row += f"|{i+1}"
        print(row)
    print("  ---------------")
    print("  a b c d e f g h\n")


def get_human_move(board):
    """Get move from human player."""
    while True:
        try:
            move_str = input("Your move (e.g., 'e2e4' or 'e7e8q' for promotion): ").strip()
            move = chess.Move.from_uci(move_str)
            if move in board.legal_moves:
                return move
            else:
                print("Illegal move. Try again.")
        except:
            print("Invalid move format. Use UCI notation (e.g., 'e2e4').")


def main():
    parser = argparse.ArgumentParser(description='Play against AlphaZero Chess AI')
    
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--mcts-simulations', type=int, default=400,
                       help='Number of MCTS simulations for AI moves (default: 400)')
    parser.add_argument('--play-as', type=str, default='white', choices=['white', 'black'],
                       help='Color to play as (default: white)')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use: cpu, cuda, or auto (default: auto)')
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Loading model from {args.checkpoint}...")
    network = AlphaZeroNet.load(args.checkpoint, device=device)
    network.eval()
    
    encoder = ChessEncoder()
    mcts = MCTS(network, encoder, num_simulations=args.mcts_simulations, temperature=0.1)
    
    board = chess.Board()
    history = []
    
    human_color = chess.WHITE if args.play_as == 'white' else chess.BLACK
    
    print(f"\nYou are playing as {args.play_as.upper()}")
    print("Enter moves in UCI format (e.g., 'e2e4' for pawn to e4)")
    print("Enter 'quit' to exit\n")
    
    while not board.is_game_over():
        print_board(board)
        
        if board.turn == human_color:
            # Human's turn
            print(f"{args.play_as.upper()}'s turn")
            move_input = input("Your move: ").strip()
            
            if move_input.lower() == 'quit':
                print("Game ended by player.")
                break
            
            try:
                move = chess.Move.from_uci(move_input)
                if move in board.legal_moves:
                    history.append(board.copy())
                    board.push(move)
                else:
                    print("Illegal move. Try again.")
                    continue
            except:
                print("Invalid move format. Use UCI notation (e.g., 'e2e4').")
                continue
        else:
            # AI's turn
            ai_color = "WHITE" if board.turn == chess.WHITE else "BLACK"
            print(f"{ai_color}'s turn (AI thinking...)")
            
            move = mcts.get_move(board, history)
            print(f"AI plays: {move}")
            
            history.append(board.copy())
            board.push(move)
    
    # Game over
    print_board(board)
    print("\nGame Over!")
    print(f"Result: {board.result()}")
    
    if board.is_checkmate():
        winner = "White" if board.turn == chess.BLACK else "Black"
        print(f"Checkmate! {winner} wins!")
    elif board.is_stalemate():
        print("Stalemate!")
    elif board.is_insufficient_material():
        print("Draw by insufficient material!")
    elif board.is_fifty_moves():
        print("Draw by fifty-move rule!")
    elif board.is_repetition():
        print("Draw by repetition!")


if __name__ == '__main__':
    main()

