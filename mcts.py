"""
Monte Carlo Tree Search implementation for AlphaZero.
Uses neural network to guide search through chess game tree.
"""

import math
import numpy as np
import chess
from chess_encoder import ChessEncoder


class MCTSNode:
    """Node in the Monte Carlo Tree Search."""
    
    def __init__(self, board, parent=None, move=None, prior_prob=0.0):
        self.board = board.copy()
        self.parent = parent
        self.move = move  # Move that led to this node
        self.prior_prob = prior_prob  # Prior probability from policy network
        
        self.children = {}  # Dictionary of move -> MCTSNode
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False
        
    def value(self):
        """Return average value of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def is_leaf(self):
        """Check if this is a leaf node (not expanded)."""
        return not self.is_expanded
    
    def select_child(self, c_puct=1.0):
        """
        Select child with highest UCB score.
        
        UCB = Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        
        Args:
            c_puct: Exploration constant
            
        Returns:
            Selected child node
        """
        best_score = -float('inf')
        best_child = None
        
        for move, child in self.children.items():
            # Q value (average value from child's perspective)
            q_value = -child.value() if child.visit_count > 0 else 0.0
            
            # Upper confidence bound
            u_value = (c_puct * child.prior_prob * 
                      math.sqrt(self.visit_count) / (1 + child.visit_count))
            
            score = q_value + u_value
            
            if score > best_score:
                best_score = score
                best_child = child
        
        return best_child
    
    def expand(self, policy_probs, encoder):
        """
        Expand this node by adding all legal moves as children.
        
        Args:
            policy_probs: Policy probabilities from neural network
            encoder: ChessEncoder instance
        """
        if self.is_expanded:
            return
        
        legal_moves = list(self.board.legal_moves)
        
        # Get probabilities for legal moves
        move_probs = {}
        total_prob = 0.0
        
        for move in legal_moves:
            move_idx = encoder.encode_move(move)
            if move_idx < len(policy_probs):
                prob = policy_probs[move_idx]
                move_probs[move] = prob
                total_prob += prob
        
        # Normalize probabilities
        if total_prob > 0:
            for move in move_probs:
                move_probs[move] /= total_prob
        else:
            # Uniform distribution if all probs are zero
            for move in legal_moves:
                move_probs[move] = 1.0 / len(legal_moves)
        
        # Create child nodes
        for move, prob in move_probs.items():
            new_board = self.board.copy()
            new_board.push(move)
            self.children[move] = MCTSNode(new_board, parent=self, move=move, prior_prob=prob)
        
        self.is_expanded = True
    
    def backup(self, value):
        """
        Backup value through the tree.
        
        Args:
            value: Value to backup (from current player's perspective)
        """
        node = self
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            value = -value  # Flip value for opponent
            node = node.parent


class MCTS:
    """Monte Carlo Tree Search using neural network guidance."""
    
    def __init__(self, network, encoder, num_simulations=800, c_puct=1.0, temperature=1.0):
        """
        Initialize MCTS.
        
        Args:
            network: AlphaZero neural network
            encoder: ChessEncoder instance
            num_simulations: Number of MCTS simulations per move
            c_puct: Exploration constant
            temperature: Temperature for move selection (higher = more exploration)
        """
        self.network = network
        self.encoder = encoder
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        
    def search(self, board, history=None):
        """
        Perform MCTS search and return move probabilities.
        
        Args:
            board: Current chess board position
            history: Optional list of previous board positions
            
        Returns:
            tuple: (move_probs, root_value)
                - move_probs: Dictionary of move -> probability
                - root_value: Value estimate of root position
        """
        root = MCTSNode(board)
        
        # Run simulations
        for _ in range(self.num_simulations):
            node = root
            search_path = [node]
            
            # Selection: traverse tree until we reach a leaf
            while not node.is_leaf() and not node.board.is_game_over():
                node = node.select_child(self.c_puct)
                search_path.append(node)
            
            # Evaluation: get value and policy from neural network
            if not node.board.is_game_over():
                state = self.encoder.encode_board(node.board, history)
                policy_probs, value = self.network.predict(state)
                
                # Expansion: add children to the leaf
                node.expand(policy_probs, self.encoder)
            else:
                # Terminal node - use actual game result
                result = node.board.result()
                if result == "1-0":
                    value = 1.0 if node.board.turn == chess.WHITE else -1.0
                elif result == "0-1":
                    value = -1.0 if node.board.turn == chess.WHITE else 1.0
                else:
                    value = 0.0
            
            # Backup: propagate value up the tree
            for search_node in reversed(search_path):
                search_node.backup(value)
                value = -value
        
        # Calculate move probabilities based on visit counts
        move_probs = {}
        total_visits = sum(child.visit_count for child in root.children.values())
        
        if total_visits > 0:
            for move, child in root.children.items():
                if self.temperature == 0:
                    # Deterministic: select most visited
                    move_probs[move] = 1.0 if child.visit_count == max(
                        c.visit_count for c in root.children.values()
                    ) else 0.0
                else:
                    # Stochastic with temperature
                    move_probs[move] = (child.visit_count ** (1.0 / self.temperature)) / \
                                      sum(c.visit_count ** (1.0 / self.temperature) 
                                          for c in root.children.values())
        
        return move_probs, root.value()
    
    def get_move(self, board, history=None):
        """
        Get best move from MCTS search.
        
        Args:
            board: Current chess board position
            history: Optional list of previous board positions
            
        Returns:
            chess.Move object
        """
        move_probs, _ = self.search(board, history)
        
        if not move_probs:
            # No legal moves (shouldn't happen)
            return None
        
        # Sample move according to probabilities
        moves = list(move_probs.keys())
        probs = list(move_probs.values())
        
        if self.temperature == 0:
            # Deterministic: select highest probability
            return moves[np.argmax(probs)]
        else:
            # Stochastic: sample from distribution
            return np.random.choice(moves, p=probs)
    
    def get_action_probs(self, board, history=None):
        """
        Get action probabilities as a numpy array.
        
        Args:
            board: Current chess board position
            history: Optional list of previous board positions
            
        Returns:
            numpy array of shape (4672,) with move probabilities
        """
        move_probs, _ = self.search(board, history)
        
        # Convert to array format
        action_probs = np.zeros(self.encoder.get_policy_size(), dtype=np.float32)
        
        for move, prob in move_probs.items():
            move_idx = self.encoder.encode_move(move)
            if move_idx < len(action_probs):
                action_probs[move_idx] = prob
        
        return action_probs

