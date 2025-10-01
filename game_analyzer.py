"""
Post-game analysis using Stockfish 17 via Chess-API.
Analyzes games to find mistakes, missed tactics, and best moves.
"""

import requests
import chess
import json
from typing import List, Dict, Tuple


class GameAnalyzer:
    """Analyze chess games using Stockfish 17 API."""
    
    API_URL = "https://chess-api.com/v1"
    
    def __init__(self, depth=12):
        """
        Initialize game analyzer.
        
        Args:
            depth: Stockfish analysis depth (12=IM level, 18=GM level)
                   Higher depth = more accurate but slower
        """
        self.depth = depth
        
    def analyze_position(self, fen: str, depth: int = None) -> Dict:
        """
        Analyze a single position with Stockfish.
        
        Args:
            fen: Board position in FEN notation
            depth: Analysis depth (uses default if None)
            
        Returns:
            Dictionary with evaluation and best move
        """
        if depth is None:
            depth = self.depth
            
        try:
            response = requests.post(
                self.API_URL,
                json={'fen': fen, 'depth': depth},
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'fen': fen,
                    'eval': data.get('eval', 0),
                    'best_move': data.get('san', ''),
                    'best_move_uci': data.get('move', ''),
                    'depth': data.get('depth', depth),
                    'text': data.get('text', ''),
                    'win_chance': data.get('winChance', 50),
                    'mate': data.get('mate'),
                    'continuation': data.get('continuationArr', [])
                }
            else:
                return {'error': f'API error: {response.status_code}'}
                
        except Exception as e:
            return {'error': str(e)}
    
    def analyze_game(self, pgn_moves: List[str], start_fen: str = None) -> Dict:
        """
        Analyze an entire game.
        
        Args:
            pgn_moves: List of moves in SAN notation
            start_fen: Starting position (None for standard start)
            
        Returns:
            Complete game analysis with evaluations and mistakes
        """
        board = chess.Board() if start_fen is None else chess.Board(start_fen)
        positions = []
        mistakes = []
        
        # Analyze starting position
        eval_before = self.analyze_position(board.fen())
        positions.append({
            'move_number': 0,
            'move': 'Start',
            'fen': board.fen(),
            'eval': eval_before.get('eval', 0),
            'best_move': eval_before.get('best_move', ''),
            'win_chance': eval_before.get('win_chance', 50)
        })
        
        prev_eval = eval_before.get('eval', 0)
        
        # Analyze each move
        for i, move_san in enumerate(pgn_moves):
            move_num = (i // 2) + 1
            turn = 'White' if i % 2 == 0 else 'Black'
            
            # Make the move
            try:
                move = board.parse_san(move_san)
                board.push(move)
            except:
                continue
            
            # Analyze position after move
            analysis = self.analyze_position(board.fen())
            current_eval = analysis.get('eval', 0)
            
            # Calculate evaluation change (from current player's perspective)
            if turn == 'Black':
                eval_change = prev_eval - current_eval  # Black wants negative
            else:
                eval_change = current_eval - prev_eval  # White wants positive
            
            # Detect mistakes (evaluation loss > 1.0)
            if eval_change < -1.0:
                mistake_type = self._classify_mistake(eval_change)
                mistakes.append({
                    'move_number': move_num,
                    'turn': turn,
                    'move': move_san,
                    'eval_loss': abs(eval_change),
                    'type': mistake_type,
                    'best_move': positions[-1].get('best_move', ''),
                    'fen_before': positions[-1]['fen']
                })
            
            positions.append({
                'move_number': move_num,
                'turn': turn,
                'move': move_san,
                'fen': board.fen(),
                'eval': current_eval,
                'best_move': analysis.get('best_move', ''),
                'win_chance': analysis.get('win_chance', 50),
                'eval_change': eval_change
            })
            
            prev_eval = current_eval
        
        return {
            'positions': positions,
            'mistakes': mistakes,
            'final_eval': positions[-1]['eval'] if positions else 0,
            'total_moves': len(pgn_moves)
        }
    
    def _classify_mistake(self, eval_loss: float) -> str:
        """Classify mistake severity based on evaluation loss."""
        loss = abs(eval_loss)
        if loss > 5.0:
            return 'Blunder'
        elif loss > 2.0:
            return 'Mistake'
        elif loss > 1.0:
            return 'Inaccuracy'
        return 'Minor'
    
    def generate_report(self, analysis: Dict) -> str:
        """Generate a human-readable analysis report."""
        positions = analysis['positions']
        mistakes = analysis['mistakes']
        
        report = []
        report.append("=" * 60)
        report.append("GAME ANALYSIS REPORT")
        report.append("Powered by Stockfish 17 (Chess-API.com)")
        report.append("=" * 60)
        report.append("")
        
        # Game summary
        report.append(f"Total Moves: {analysis['total_moves']}")
        report.append(f"Final Evaluation: {analysis['final_eval']:.2f}")
        report.append("")
        
        # Mistakes summary
        white_mistakes = [m for m in mistakes if m['turn'] == 'White']
        black_mistakes = [m for m in mistakes if m['turn'] == 'Black']
        
        report.append("MISTAKES SUMMARY:")
        report.append(f"  White: {len(white_mistakes)} mistakes")
        report.append(f"  Black: {len(black_mistakes)} mistakes")
        report.append("")
        
        # Detailed mistakes
        if mistakes:
            report.append("CRITICAL MOMENTS:")
            report.append("-" * 60)
            
            for mistake in sorted(mistakes, key=lambda x: x['eval_loss'], reverse=True)[:10]:
                report.append(f"\nMove {mistake['move_number']}. {mistake['turn']} - {mistake['type']}")
                report.append(f"  Played: {mistake['move']}")
                report.append(f"  Better: {mistake['best_move']}")
                report.append(f"  Eval Loss: {mistake['eval_loss']:.2f}")
        else:
            report.append("No significant mistakes found!")
        
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)


def analyze_game_from_history(move_list: List[str], depth: int = 12) -> Dict:
    """
    Convenience function to analyze a game from move list.
    
    Args:
        move_list: List of moves in SAN notation
        depth: Analysis depth
        
    Returns:
        Analysis dictionary
    """
    analyzer = GameAnalyzer(depth=depth)
    return analyzer.analyze_game(move_list)

