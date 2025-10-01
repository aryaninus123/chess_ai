"""
Training infrastructure for AlphaZero chess network.
Handles data loading, batching, and network optimization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import os


class ChessDataset(Dataset):
    """PyTorch Dataset for chess training data."""
    
    def __init__(self, training_data):
        """
        Initialize dataset.
        
        Args:
            training_data: List of (state, policy, value) tuples
        """
        self.states = torch.FloatTensor([example[0] for example in training_data])
        self.policies = torch.FloatTensor([example[1] for example in training_data])
        self.values = torch.FloatTensor([[example[2]] for example in training_data])
        
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        return self.states[idx], self.policies[idx], self.values[idx]


class AlphaZeroTrainer:
    """Trainer for AlphaZero network."""
    
    def __init__(self, network, learning_rate=0.001, weight_decay=1e-4, device='cpu'):
        """
        Initialize trainer.
        
        Args:
            network: AlphaZero neural network
            learning_rate: Learning rate for optimizer
            weight_decay: L2 regularization weight
            device: Device to train on ('cpu' or 'cuda')
        """
        self.network = network
        self.device = device
        self.network.to(device)
        
        self.optimizer = optim.Adam(
            network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        self.policy_loss_fn = nn.CrossEntropyLoss()
        self.value_loss_fn = nn.MSELoss()
        
        self.writer = SummaryWriter()
        self.global_step = 0
        
    def train_epoch(self, dataloader, value_loss_weight=1.0):
        """
        Train for one epoch.
        
        Args:
            dataloader: DataLoader with training data
            value_loss_weight: Weight for value loss (policy loss weight is 1.0)
            
        Returns:
            Dictionary with average losses
        """
        self.network.train()
        
        total_loss = 0.0
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0
        
        for states, target_policies, target_values in tqdm(dataloader, desc="Training"):
            states = states.to(self.device)
            target_policies = target_policies.to(self.device)
            target_values = target_values.to(self.device)
            
            # Forward pass
            policy_logits, predicted_values = self.network(states)
            
            # Calculate losses
            policy_loss = self.policy_loss_fn(policy_logits, target_policies)
            value_loss = self.value_loss_fn(predicted_values, target_values)
            
            # Combined loss
            loss = policy_loss + value_loss_weight * value_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Track losses
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            num_batches += 1
            
            # Log to tensorboard
            self.writer.add_scalar('Loss/total', loss.item(), self.global_step)
            self.writer.add_scalar('Loss/policy', policy_loss.item(), self.global_step)
            self.writer.add_scalar('Loss/value', value_loss.item(), self.global_step)
            self.global_step += 1
        
        return {
            'total_loss': total_loss / num_batches,
            'policy_loss': total_policy_loss / num_batches,
            'value_loss': total_value_loss / num_batches
        }
    
    def train(self, training_data, epochs=10, batch_size=256, value_loss_weight=1.0):
        """
        Train the network on training data.
        
        Args:
            training_data: List of (state, policy, value) tuples
            epochs: Number of training epochs
            batch_size: Batch size for training
            value_loss_weight: Weight for value loss
            
        Returns:
            List of loss dictionaries for each epoch
        """
        dataset = ChessDataset(training_data)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Set to 0 to avoid multiprocessing issues
        )
        
        epoch_losses = []
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            losses = self.train_epoch(dataloader, value_loss_weight)
            epoch_losses.append(losses)
            
            print(f"Total Loss: {losses['total_loss']:.4f}, "
                  f"Policy Loss: {losses['policy_loss']:.4f}, "
                  f"Value Loss: {losses['value_loss']:.4f}")
        
        return epoch_losses
    
    def save_checkpoint(self, filepath, epoch, losses=None):
        """
        Save training checkpoint.
        
        Args:
            filepath: Path to save checkpoint
            epoch: Current epoch number
            losses: Optional losses dictionary
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
        }
        
        if losses:
            checkpoint['losses'] = losses
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath):
        """
        Load training checkpoint.
        
        Args:
            filepath: Path to checkpoint file
            
        Returns:
            Epoch number from checkpoint
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.network.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint.get('global_step', 0)
        
        epoch = checkpoint.get('epoch', 0)
        print(f"Checkpoint loaded from {filepath}, epoch {epoch}")
        
        return epoch


class AlphaZeroTrainingPipeline:
    """Complete training pipeline for AlphaZero."""
    
    def __init__(self, network, device='cpu', checkpoint_dir='checkpoints'):
        """
        Initialize training pipeline.
        
        Args:
            network: AlphaZero neural network
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
        """
        self.network = network
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.trainer = AlphaZeroTrainer(network, device=device)
        self.iteration = 0
        
    def train_iteration(self, training_data, epochs=10, batch_size=256):
        """
        Run one training iteration.
        
        Args:
            training_data: List of (state, policy, value) tuples
            epochs: Number of epochs to train
            batch_size: Batch size
            
        Returns:
            List of losses
        """
        print(f"\n{'='*60}")
        print(f"Training Iteration {self.iteration + 1}")
        print(f"{'='*60}")
        
        losses = self.trainer.train(training_data, epochs, batch_size)
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f'checkpoint_iter_{self.iteration + 1}.pt'
        )
        self.trainer.save_checkpoint(checkpoint_path, self.iteration + 1, losses[-1])
        
        self.iteration += 1
        
        return losses
    
    def run_training_loop(self, num_iterations=10, games_per_iteration=100,
                         mcts_simulations=800, epochs_per_iteration=10):
        """
        Run the complete AlphaZero training loop.
        
        Args:
            num_iterations: Number of training iterations
            games_per_iteration: Number of self-play games per iteration
            mcts_simulations: Number of MCTS simulations per move
            epochs_per_iteration: Number of training epochs per iteration
        """
        from self_play import generate_self_play_data
        
        for iteration in range(num_iterations):
            # Generate self-play data
            print(f"\nIteration {iteration + 1}/{num_iterations}: Generating self-play games...")
            training_data = generate_self_play_data(
                self.network,
                num_games=games_per_iteration,
                mcts_simulations=mcts_simulations,
                save_path=os.path.join(self.checkpoint_dir, f'games_iter_{iteration + 1}.npz')
            )
            
            # Train on generated data
            self.train_iteration(training_data, epochs=epochs_per_iteration)
            
        print("\nTraining complete!")

