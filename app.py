"""
Flask web application for playing chess against the AlphaZero AI.
Beautiful, modern interface with drag-and-drop chess board.
"""

from flask import Flask, render_template, request, jsonify, session
import chess
import torch
import secrets
from neural_network import AlphaZeroNet
from mcts import MCTS
from chess_encoder import ChessEncoder
from game_analyzer import GameAnalyzer

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

# Global variables for the AI
MODEL_PATH = 'checkpoints/checkpoint_iter_10.pt'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Loading AI model from {MODEL_PATH}...")
# Create network with same architecture as training (10 blocks, 128 channels)
network = AlphaZeroNet(num_residual_blocks=10, num_channels=128)
checkpoint = torch.load(MODEL_PATH, map_location=device)
network.load_state_dict(checkpoint['model_state_dict'])
network.to(device)
network.eval()
encoder = ChessEncoder()
mcts = MCTS(network, encoder, num_simulations=100, temperature=0.1)
print("AI model loaded successfully!")


@app.route('/')
def index():
    """Serve the main game page."""
    return render_template('index.html')


@app.route('/new_game', methods=['POST'])
def new_game():
    """Start a new game."""
    data = request.json
    player_color = data.get('color', 'white')
    
    session['board'] = chess.Board().fen()
    session['history'] = []
    session['player_color'] = player_color
    session['move_count'] = 0
    
    response = {
        'fen': session['board'],
        'player_color': player_color,
        'message': f'New game started! You are playing as {player_color.upper()}.'
    }
    
    # If player chose black, AI makes first move
    if player_color == 'black':
        board = chess.Board()
        ai_move = mcts.get_move(board, [])
        board.push(ai_move)
        
        session['board'] = board.fen()
        session['history'] = [chess.Board().fen()]
        session['move_count'] = 1
        
        response['fen'] = board.fen()
        response['ai_move'] = ai_move.uci()
        response['message'] = f'AI (White) played: {board.san(ai_move)}'
    
    return jsonify(response)


@app.route('/make_move', methods=['POST'])
def make_move():
    """Process player move and get AI response."""
    try:
        data = request.json
        move_uci = data.get('move')
        
        # Get current board state
        board = chess.Board(session.get('board', chess.Board().fen()))
        history = [chess.Board(fen) for fen in session.get('history', [])]
        
        # Validate and make player move
        try:
            move = chess.Move.from_uci(move_uci)
            if move not in board.legal_moves:
                return jsonify({'error': 'Illegal move'}), 400
        except:
            return jsonify({'error': 'Invalid move format'}), 400
        
        player_san = board.san(move)
        history.append(board.copy())
        board.push(move)
        session['move_count'] = session.get('move_count', 0) + 1
        
        # Check if game is over after player move
        if board.is_game_over():
            session['board'] = board.fen()
            session['history'] = [b.fen() for b in history]
            return jsonify({
                'fen': board.fen(),
                'game_over': True,
                'result': board.result(),
                'message': get_game_over_message(board)
            })
        
        # AI's turn
        print(f"AI thinking (move {session['move_count']})...")
        ai_move = mcts.get_move(board, history)
        ai_san = board.san(ai_move)
        
        history.append(board.copy())
        board.push(ai_move)
        session['move_count'] += 1
        
        # Update session
        session['board'] = board.fen()
        session['history'] = [b.fen() for b in history]
        
        response = {
            'fen': board.fen(),
            'ai_move': ai_move.uci(),
            'player_move_san': player_san,
            'ai_move_san': ai_san,
            'message': f'You: {player_san} | AI: {ai_san}',
            'game_over': board.is_game_over()
        }
        
        if board.is_game_over():
            response['result'] = board.result()
            response['message'] = get_game_over_message(board)
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Error in make_move: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/get_ai_move', methods=['POST'])
def get_ai_move():
    """Get AI move for current position (used when AI plays first)."""
    try:
        board = chess.Board(session.get('board', chess.Board().fen()))
        history = [chess.Board(fen) for fen in session.get('history', [])]
        
        ai_move = mcts.get_move(board, history)
        ai_san = board.san(ai_move)
        
        history.append(board.copy())
        board.push(ai_move)
        
        session['board'] = board.fen()
        session['history'] = [b.fen() for b in history]
        session['move_count'] = session.get('move_count', 0) + 1
        
        return jsonify({
            'fen': board.fen(),
            'ai_move': ai_move.uci(),
            'ai_move_san': ai_san,
            'message': f'AI played: {ai_san}',
            'game_over': board.is_game_over()
        })
        
    except Exception as e:
        print(f"Error in get_ai_move: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/game_state', methods=['GET'])
def game_state():
    """Get current game state."""
    return jsonify({
        'fen': session.get('board', chess.Board().fen()),
        'player_color': session.get('player_color', 'white'),
        'move_count': session.get('move_count', 0)
    })


@app.route('/analyze_game', methods=['POST'])
def analyze_game():
    """Analyze the completed game with Stockfish."""
    try:
        data = request.json
        move_history = data.get('moves', [])
        depth = data.get('depth', 12)  # Default depth 12 (IM level)
        
        if not move_history:
            return jsonify({'error': 'No moves to analyze'}), 400
        
        print(f"Analyzing game with {len(move_history)} moves at depth {depth}...")
        
        # Analyze the game
        analyzer = GameAnalyzer(depth=depth)
        analysis = analyzer.analyze_game(move_history)
        
        # Generate text report
        report = analyzer.generate_report(analysis)
        
        # Extract key insights
        mistakes_by_player = {
            'white': [m for m in analysis['mistakes'] if m['turn'] == 'White'],
            'black': [m for m in analysis['mistakes'] if m['turn'] == 'Black']
        }
        
        return jsonify({
            'success': True,
            'report': report,
            'positions': analysis['positions'],
            'mistakes': analysis['mistakes'],
            'white_mistakes': len(mistakes_by_player['white']),
            'black_mistakes': len(mistakes_by_player['black']),
            'final_eval': analysis['final_eval'],
            'total_moves': analysis['total_moves']
        })
        
    except Exception as e:
        print(f"Error analyzing game: {e}")
        return jsonify({'error': str(e)}), 500


def get_game_over_message(board):
    """Generate game over message."""
    result = board.result()
    
    if board.is_checkmate():
        winner = "White" if board.turn == chess.BLACK else "Black"
        return f"Checkmate! {winner} wins! 🎉"
    elif board.is_stalemate():
        return "Stalemate! Game drawn. 🤝"
    elif board.is_insufficient_material():
        return "Draw by insufficient material. 🤝"
    elif board.is_fifty_moves():
        return "Draw by fifty-move rule. 🤝"
    elif board.is_repetition():
        return "Draw by repetition. 🤝"
    else:
        return f"Game over: {result}"


if __name__ == '__main__':
    print("\n" + "="*60)
    print("AlphaZero Chess AI - Web Interface")
    print("="*60)
    print("\nStarting server...")
    print("Open your browser to: http://localhost:5001")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5001)

