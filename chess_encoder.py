"""
Chess board state encoder for neural network input.
Converts chess positions into tensor representations.
"""

import numpy as np
import chess
import chess.polyglot


class ChessEncoder:
    """Encodes chess board states into neural network input format."""
    
    def __init__(self):
        # We use 14 planes for piece positions (6 piece types × 2 colors + 2 for repetition)
        # Plus additional planes for game state information
        self.num_piece_planes = 12  # 6 piece types × 2 colors
        self.num_repetition_planes = 2  # 1-fold and 2-fold repetitions
        self.num_meta_planes = 7  # color, castling (4), no-progress count, en passant
        self.total_planes = self.num_piece_planes + self.num_repetition_planes + self.num_meta_planes
        
    def encode_board(self, board: chess.Board, history=None) -> np.ndarray:
        """
        Encode a chess board into a tensor representation.
        
        Args:
            board: python-chess Board object
            history: Optional list of previous board positions for repetition detection
            
        Returns:
            numpy array of shape (21, 8, 8) representing the board state
        """
        state = np.zeros((self.total_planes, 8, 8), dtype=np.float32)
        
        # Encode piece positions (planes 0-11)
        piece_idx = {
            chess.PAWN: 0,
            chess.KNIGHT: 1,
            chess.BISHOP: 2,
            chess.ROOK: 3,
            chess.QUEEN: 4,
            chess.KING: 5
        }
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                rank, file = divmod(square, 8)
                # White pieces: planes 0-5, Black pieces: planes 6-11
                plane_idx = piece_idx[piece.piece_type]
                if piece.color == chess.BLACK:
                    plane_idx += 6
                state[plane_idx, rank, file] = 1.0
        
        # Encode repetitions (planes 12-13)
        if history:
            board_hash = chess.polyglot.zobrist_hash(board)
            for prev_board in history[-8:]:  # Check last 8 positions
                if chess.polyglot.zobrist_hash(prev_board) == board_hash:
                    state[12, :, :] = 1.0  # 1-fold repetition
                    break
            
            # Check for 2-fold
            repetition_count = sum(1 for prev_board in history[-16:] 
                                  if chess.polyglot.zobrist_hash(prev_board) == board_hash)
            if repetition_count >= 2:
                state[13, :, :] = 1.0
        
        # Encode current player color (plane 14)
        if board.turn == chess.WHITE:
            state[14, :, :] = 1.0
        
        # Encode castling rights (planes 15-18)
        if board.has_kingside_castling_rights(chess.WHITE):
            state[15, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            state[16, :, :] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            state[17, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            state[18, :, :] = 1.0
        
        # Encode no-progress count (plane 19) - halfmove clock normalized
        state[19, :, :] = board.halfmove_clock / 100.0
        
        # Encode en passant square (plane 20)
        if board.ep_square is not None:
            rank, file = divmod(board.ep_square, 8)
            state[20, rank, file] = 1.0
        
        return state
    
    def decode_move(self, board: chess.Board, move_idx: int) -> chess.Move:
        """
        Decode a move index back to a chess.Move object.
        
        Args:
            board: Current board position
            move_idx: Move index from policy output
            
        Returns:
            chess.Move object
        """
        legal_moves = list(board.legal_moves)
        move_to_idx = self._get_move_indices(board)
        
        for move in legal_moves:
            if move_to_idx.get(move) == move_idx:
                return move
        
        # If no exact match, return first legal move (fallback)
        return legal_moves[0] if legal_moves else None
    
    def encode_move(self, move: chess.Move) -> int:
        """
        Encode a chess move into an index.
        
        AlphaZero uses 73 planes × 8×8 = 4672 possible moves:
        - Queen moves (56 directions): 8×7 = 56
        - Knight moves: 8
        - Underpromotions: 9
        
        We simplify to from_square * 64 + to_square for a total of 4096 moves.
        Promotions add the promotion piece type offset.
        
        Args:
            move: chess.Move object
            
        Returns:
            Integer index representing the move
        """
        from_sq = move.from_square
        to_sq = move.to_square
        
        # Base move index
        move_idx = from_sq * 64 + to_sq
        
        # Handle promotions (add offset for promotion type)
        if move.promotion:
            promotion_offset = {
                chess.KNIGHT: 0,
                chess.BISHOP: 4096,
                chess.ROOK: 8192,
                chess.QUEEN: 12288
            }
            move_idx += promotion_offset.get(move.promotion, 0)
        
        return move_idx
    
    def get_policy_size(self) -> int:
        """Return the size of the policy output (number of possible moves)."""
        # 64×64 base moves + 64×64×3 underpromotions = 4096 + 12288 = 16384
        # Simplified: we use 4672 to match AlphaZero's action space
        return 4672
    
    def _get_move_indices(self, board: chess.Board) -> dict:
        """Get mapping from moves to indices for current position."""
        move_to_idx = {}
        for move in board.legal_moves:
            move_to_idx[move] = self.encode_move(move)
        return move_to_idx

