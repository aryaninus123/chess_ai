// Chess AI Game Logic

let board = null;
let game = new Chess();
let playerColor = 'white';
let gameActive = false;
let moveHistory = [];
let sanMoveHistory = [];  // Track moves in SAN notation for analysis

// Initialize the board
function initBoard() {
    const config = {
        draggable: true,
        position: 'start',
        onDragStart: onDragStart,
        onDrop: onDrop,
        onSnapEnd: onSnapEnd,
        pieceTheme: 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png'
    };
    
    board = Chessboard('board', config);
}

// Validate drag start
function onDragStart(source, piece, position, orientation) {
    // Don't allow moves if game is over
    if (game.game_over()) return false;
    
    // Don't allow moves if game not active
    if (!gameActive) return false;
    
    // Only pick up pieces for the side to move
    if ((game.turn() === 'w' && piece.search(/^b/) !== -1) ||
        (game.turn() === 'b' && piece.search(/^w/) !== -1)) {
        return false;
    }
    
    // Only allow player to move their own pieces
    if ((playerColor === 'white' && piece.search(/^b/) !== -1) ||
        (playerColor === 'black' && piece.search(/^w/) !== -1)) {
        return false;
    }
}

// Handle piece drop
function onDrop(source, target) {
    // See if the move is legal
    const move = game.move({
        from: source,
        to: target,
        promotion: 'q' // Always promote to queen for simplicity
    });
    
    // Illegal move
    if (move === null) return 'snapback';
    
    // Legal move - send to server
    makeMove(move.from + move.to + (move.promotion || ''));
}

// Update board position after the piece snap
function onSnapEnd() {
    board.position(game.fen());
}

// Make a move and get AI response
async function makeMove(moveUci) {
    showThinking(true);
    
    try {
        const response = await fetch('/make_move', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ move: moveUci })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            // Update board with new position
            game.load(data.fen);
            board.position(data.fen);
            
            // Add to move history
            addMoveToHistory(data.player_move_san, data.ai_move_san);
            
            // Update last move display
            updateLastMove(data.player_move_san, data.ai_move_san);
            
            // Update move count
            updateMoveCount();
            
            // Show message
            showMessage(data.message, 'success');
            
            // Add moves to SAN history
            sanMoveHistory.push(data.player_move_san);
            if (data.ai_move_san) {
                sanMoveHistory.push(data.ai_move_san);
            }
            
            // Check if game is over
            if (data.game_over) {
                gameActive = false;
                showMessage(data.message, 'success');
                updateGameStatus('Game Over');
                showAnalysisButton();
            }
        } else {
            // Error - revert move
            game.undo();
            board.position(game.fen());
            showMessage(data.error || 'Invalid move', 'error');
        }
    } catch (error) {
        console.error('Error:', error);
        showMessage('Error communicating with server', 'error');
        game.undo();
        board.position(game.fen());
    } finally {
        showThinking(false);
    }
}

// Start a new game
async function newGame() {
    try {
        const response = await fetch('/new_game', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ color: playerColor })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            // Reset game state
            game.reset();
            game.load(data.fen);
            board.position(data.fen);
            
            // Set board orientation
            board.orientation(playerColor);
            
            // Update UI
            gameActive = true;
            moveHistory = [];
            sanMoveHistory = [];  // Reset SAN history
            updateMoveHistory();
            updateGameStatus('Game in progress');
            updatePlayerColor();
            updateMoveCount();
            updateLastMove('', '');
            hideAnalysisButton();
            
            showMessage(data.message, 'success');
            
            // If AI moved first (player is black), update display
            if (data.ai_move) {
                updateLastMove('', data.message.split(': ')[1]);
                addMoveToHistory('', data.message.split(': ')[1]);
            }
        } else {
            showMessage('Error starting new game', 'error');
        }
    } catch (error) {
        console.error('Error:', error);
        showMessage('Error communicating with server', 'error');
    }
}

// Show/hide thinking overlay
function showThinking(show) {
    const overlay = document.getElementById('thinking-overlay');
    overlay.style.display = show ? 'flex' : 'none';
}

// Show message banner
function showMessage(message, type = 'success') {
    const banner = document.getElementById('message-banner');
    const text = document.getElementById('message-text');
    
    text.textContent = message;
    banner.className = 'message-banner';
    if (type === 'error') {
        banner.classList.add('error');
    }
    
    banner.style.display = 'flex';
    
    // Auto-hide after 5 seconds
    setTimeout(() => {
        banner.style.display = 'none';
    }, 5000);
}

// Update game status
function updateGameStatus(status) {
    document.getElementById('game-status').textContent = status;
}

// Update move count
function updateMoveCount() {
    const moveNum = Math.floor(game.history().length / 2) + 1;
    document.getElementById('move-count').textContent = moveNum;
}

// Update player color display
function updatePlayerColor() {
    const colorText = playerColor.charAt(0).toUpperCase() + playerColor.slice(1);
    document.getElementById('player-color').textContent = colorText;
}

// Update last move display
function updateLastMove(playerMove, aiMove) {
    const display = document.getElementById('last-move');
    if (!playerMove && !aiMove) {
        display.textContent = 'No moves yet';
    } else if (playerMove && aiMove) {
        display.textContent = `You: ${playerMove} | AI: ${aiMove}`;
    } else if (aiMove) {
        display.textContent = `AI: ${aiMove}`;
    }
}

// Add move to history
function addMoveToHistory(playerMove, aiMove) {
    const moveNum = Math.floor(moveHistory.length / 2) + 1;
    moveHistory.push({ num: moveNum, player: playerMove, ai: aiMove });
    updateMoveHistory();
}

// Update move history display
function updateMoveHistory() {
    const container = document.getElementById('move-history');
    
    if (moveHistory.length === 0) {
        container.innerHTML = '<p class="no-moves">No moves yet. Start a game to begin!</p>';
        return;
    }
    
    let html = '';
    for (let i = moveHistory.length - 1; i >= 0; i--) {
        const move = moveHistory[i];
        const moveText = move.player && move.ai 
            ? `${move.player} | ${move.ai}`
            : move.ai || move.player;
        html += `
            <div class="move-entry">
                <span class="move-number">${move.num}.</span>
                ${moveText}
            </div>
        `;
    }
    
    container.innerHTML = html;
}

// Event Listeners
document.addEventListener('DOMContentLoaded', function() {
    // Initialize board
    initBoard();
    
    // Color selection
    document.querySelectorAll('.color-btn').forEach(btn => {
        btn.addEventListener('click', function() {
            document.querySelectorAll('.color-btn').forEach(b => b.classList.remove('active'));
            this.classList.add('active');
            playerColor = this.dataset.color;
        });
    });
    
    // New game button
    document.getElementById('new-game-btn').addEventListener('click', newGame);
    
    // Flip board button
    document.getElementById('flip-board').addEventListener('click', function() {
        board.flip();
    });
    
    // Close message button
    document.getElementById('close-message').addEventListener('click', function() {
        document.getElementById('message-banner').style.display = 'none';
    });
    
    // Analyze game button
    document.getElementById('analyze-game-btn').addEventListener('click', analyzeGame);
    
    // Close analysis modal
    document.getElementById('close-analysis').addEventListener('click', function() {
        document.getElementById('analysis-modal').style.display = 'none';
    });
    
    // Initial message
    showMessage('Welcome! Select your color and click "Start New Game" to begin.', 'success');
});

// Show/hide analysis button
function showAnalysisButton() {
    document.getElementById('analyze-game-btn').style.display = 'block';
}

function hideAnalysisButton() {
    document.getElementById('analyze-game-btn').style.display = 'none';
}

// Analyze game with Stockfish
async function analyzeGame() {
    if (sanMoveHistory.length === 0) {
        showMessage('No moves to analyze!', 'error');
        return;
    }
    
    showMessage('Analyzing game with Stockfish 17... This may take a moment.', 'success');
    document.getElementById('analyze-game-btn').disabled = true;
    document.getElementById('analyze-game-btn').textContent = 'Analyzing...';
    
    try {
        const response = await fetch('/analyze_game', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                moves: sanMoveHistory,
                depth: 12  // IM level analysis
            })
        });
        
        const data = await response.json();
        
        if (response.ok && data.success) {
            displayAnalysis(data);
        } else {
            showMessage(data.error || 'Analysis failed', 'error');
        }
    } catch (error) {
        console.error('Analysis error:', error);
        showMessage('Error analyzing game', 'error');
    } finally {
        document.getElementById('analyze-game-btn').disabled = false;
        document.getElementById('analyze-game-btn').innerHTML = '<i class="fas fa-chart-line"></i> Analyze Game';
    }
}

// Display analysis results
function displayAnalysis(data) {
    const modal = document.getElementById('analysis-modal');
    const content = document.getElementById('analysis-content');
    
    let html = `
        <div class="analysis-summary">
            <h3><i class="fas fa-trophy"></i> Game Summary</h3>
            <div class="summary-grid">
                <div class="summary-item">
                    <div class="summary-label">Total Moves</div>
                    <div class="summary-value">${data.total_moves}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Final Evaluation</div>
                    <div class="summary-value">${data.final_eval.toFixed(2)}</div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">Your Mistakes</div>
                    <div class="summary-value ${playerColor === 'white' ? 'white-mistakes' : 'black-mistakes'}">
                        ${playerColor === 'white' ? data.white_mistakes : data.black_mistakes}
                    </div>
                </div>
                <div class="summary-item">
                    <div class="summary-label">AI Mistakes</div>
                    <div class="summary-value ${playerColor === 'black' ? 'white-mistakes' : 'black-mistakes'}">
                        ${playerColor === 'black' ? data.white_mistakes : data.black_mistakes}
                    </div>
                </div>
            </div>
        </div>
    `;
    
    if (data.mistakes && data.mistakes.length > 0) {
        html += `
            <div class="mistakes-section">
                <h3><i class="fas fa-exclamation-triangle"></i> Key Mistakes</h3>
                <div class="mistakes-list">
        `;
        
        // Show top 5 mistakes
        const topMistakes = data.mistakes
            .sort((a, b) => b.eval_loss - a.eval_loss)
            .slice(0, 5);
        
        topMistakes.forEach(mistake => {
            const isPlayerMistake = (playerColor === 'white' && mistake.turn === 'White') ||
                                   (playerColor === 'black' && mistake.turn === 'Black');
            const playerLabel = isPlayerMistake ? 'You' : 'AI';
            
            html += `
                <div class="mistake-item ${mistake.type.toLowerCase()}">
                    <div class="mistake-header">
                        <span class="mistake-type">${mistake.type}</span>
                        <span class="mistake-move">Move ${mistake.move_number}. ${playerLabel}</span>
                    </div>
                    <div class="mistake-details">
                        <div>Played: <strong>${mistake.move}</strong></div>
                        <div>Better: <strong>${mistake.best_move}</strong></div>
                        <div>Eval Loss: <strong>${mistake.eval_loss.toFixed(2)}</strong></div>
                    </div>
                </div>
            `;
        });
        
        html += `
                </div>
            </div>
        `;
    } else {
        html += `
            <div class="no-mistakes">
                <i class="fas fa-check-circle"></i>
                <p>No significant mistakes found! Great game!</p>
            </div>
        `;
    }
    
    html += `
        <div class="analysis-footer">
            <p><small>Powered by Stockfish 17 via <a href="https://chess-api.com/" target="_blank">Chess-API.com</a></small></p>
        </div>
    `;
    
    content.innerHTML = html;
    modal.style.display = 'flex';
    
    showMessage('Analysis complete!', 'success');
}

