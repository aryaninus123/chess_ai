"""
AlphaZero-style neural network architecture for chess.
Features a shared residual tower with policy and value heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Residual block with two convolutional layers."""
    
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class PolicyHead(nn.Module):
    """Policy head that outputs move probabilities."""
    
    def __init__(self, in_channels, num_actions=4672):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 32, kernel_size=1)
        self.bn = nn.BatchNorm2d(32)
        self.fc = nn.Linear(32 * 8 * 8, num_actions)
        
    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x  # Return logits (apply softmax during inference)


class ValueHead(nn.Module):
    """Value head that outputs position evaluation [-1, 1]."""
    
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 32, kernel_size=1)
        self.bn = nn.BatchNorm2d(32)
        self.fc1 = nn.Linear(32 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 1)
        
    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return x


class AlphaZeroNet(nn.Module):
    """
    AlphaZero neural network architecture.
    
    Architecture:
    - Input: 21 × 8 × 8 (board representation)
    - Convolutional block
    - Residual tower (configurable depth)
    - Policy head: outputs move probabilities
    - Value head: outputs position evaluation
    """
    
    def __init__(self, num_residual_blocks=19, num_channels=256, input_channels=21):
        super().__init__()
        
        self.num_residual_blocks = num_residual_blocks
        self.num_channels = num_channels
        
        # Initial convolutional block
        self.conv_input = nn.Conv2d(input_channels, num_channels, kernel_size=3, padding=1)
        self.bn_input = nn.BatchNorm2d(num_channels)
        
        # Residual tower
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(num_channels) for _ in range(num_residual_blocks)
        ])
        
        # Policy and value heads
        self.policy_head = PolicyHead(num_channels)
        self.value_head = ValueHead(num_channels)
        
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 21, 8, 8)
            
        Returns:
            tuple: (policy_logits, value)
                - policy_logits: (batch_size, 4672) - move probabilities (logits)
                - value: (batch_size, 1) - position evaluation in [-1, 1]
        """
        # Initial convolution
        x = F.relu(self.bn_input(self.conv_input(x)))
        
        # Residual tower
        for block in self.residual_blocks:
            x = block(x)
        
        # Policy and value heads
        policy = self.policy_head(x)
        value = self.value_head(x)
        
        return policy, value
    
    def predict(self, board_state):
        """
        Make a prediction for a single board state.
        
        Args:
            board_state: numpy array of shape (21, 8, 8)
            
        Returns:
            tuple: (policy_probs, value)
                - policy_probs: numpy array of move probabilities
                - value: float value in [-1, 1]
        """
        self.eval()
        with torch.no_grad():
            # Add batch dimension
            state_tensor = torch.FloatTensor(board_state).unsqueeze(0)
            if next(self.parameters()).is_cuda:
                state_tensor = state_tensor.cuda()
            
            policy_logits, value = self.forward(state_tensor)
            
            # Apply softmax to get probabilities
            policy_probs = F.softmax(policy_logits, dim=1)
            
            return policy_probs.cpu().numpy()[0], value.cpu().item()
    
    def save(self, filepath):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.state_dict(),
            'num_residual_blocks': self.num_residual_blocks,
            'num_channels': self.num_channels
        }, filepath)
    
    @classmethod
    def load(cls, filepath, device='cpu'):
        """Load model from checkpoint."""
        checkpoint = torch.load(filepath, map_location=device)
        model = cls(
            num_residual_blocks=checkpoint['num_residual_blocks'],
            num_channels=checkpoint['num_channels']
        )
        model.load_state_dict(checkpoint['model_state_dict'])
        return model


def create_alphazero_net(num_residual_blocks=19, num_channels=256):
    """
    Factory function to create an AlphaZero network.
    
    Args:
        num_residual_blocks: Number of residual blocks (default 19, same as AlphaZero)
        num_channels: Number of channels in residual blocks (default 256)
        
    Returns:
        AlphaZeroNet instance
    """
    return AlphaZeroNet(num_residual_blocks, num_channels)

