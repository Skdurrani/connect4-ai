import numpy as np

from engine import *
WIN_SCORE = 1000000


def score_window(window, player):
    """Score a group of 4 cells for the player."""
    if player == AI:
        opponent = HUMAN
    else:
        opponent = AI

    own = 0
    opp = 0
    empty = 0
    for cell in window:
        if cell == player:
            own = own + 1
        elif cell == opponent:
            opp = opp + 1
        else:
            empty = empty + 1

    score = 0
    if own == 4:
        score = score + 100
    elif own == 3 and empty == 1:
        score = score + 5
    elif own == 2 and empty == 2:
        score = score + 2

    if opp == 3 and empty == 1:
        score = score - 4
    return score


def evaluate(board, player):
    """Score the whole board for the player."""
    score = 0

    # centre column gets a bonus
    for r in range(ROWS):
        if board[r][3] == player:
            score = score + 3

    # horizontal windows
    for r in range(ROWS):
        for c in range(COLS - 3):
            window = [board[r][c], board[r][c+1], board[r][c+2], board[r][c+3]]
            score = score + score_window(window, player)

    # vertical windows
    for r in range(ROWS - 3):
        for c in range(COLS):
            window = [board[r][c], board[r+1][c], board[r+2][c], board[r+3][c]]
            score = score + score_window(window, player)

    # diagonal windows (down-right)
    for r in range(ROWS - 3):
        for c in range(COLS - 3):
            window = [board[r][c], board[r+1][c+1], board[r+2][c+2], board[r+3][c+3]]
            score = score + score_window(window, player)

    # diagonal windows (down-left)
    for r in range(ROWS - 3):
        for c in range(3, COLS):
            window = [board[r][c], board[r+1][c-1], board[r+2][c-2], board[r+3][c-3]]
            score = score + score_window(window, player)

    return score


def order_moves(moves):
    """Put the centre columns first (helps pruning)."""
    order = [3, 2, 4, 1, 5, 0, 6]
    result = []
    for col in order:
        if col in moves:
            result.append(col)
    return result


nodes_searched = 0


def minimax(board, depth, alpha, beta, maximizing, eval_fn=evaluate):
    """Returns (score, column)."""
    global nodes_searched
    nodes_searched = nodes_searched + 1

    if check_win(board, AI):
        return (WIN_SCORE + depth, None)
    if check_win(board, HUMAN):
        return (-WIN_SCORE - depth, None)

    valid_moves = get_valid_moves(board)
    if len(valid_moves) == 0:
        return (0, None)
    if depth == 0:
        return (eval_fn(board, AI), None)

    moves = order_moves(valid_moves)
    best_col = moves[0]

    if maximizing:
        best_score = -10000000
        for col in moves:
            child = drop_disc(board, col, AI)
            score = minimax(child, depth - 1, alpha, beta, False, eval_fn)[0]
            if score > best_score:
                best_score = score
                best_col = col
            if best_score > alpha:
                alpha = best_score
            if alpha >= beta:
                break
        return (best_score, best_col)
    else:
        best_score = 10000000
        for col in moves:
            child = drop_disc(board, col, HUMAN)
            score = minimax(child, depth - 1, alpha, beta, True, eval_fn)[0]
            if score < best_score:
                best_score = score
                best_col = col
            if best_score < beta:
                beta = best_score
            if alpha >= beta:
                break
        return (best_score, best_col)


def best_move(board, depth, eval_fn=evaluate):
    """The column the AI plays."""
    result = minimax(board, depth, -10000000, 10000000, True, eval_fn)
    return result[1]
def minimax_no_pruning(board, depth, maximizing):
    """Same search as minimax, but without alpha-beta. For comparison only."""
    global nodes_searched
    nodes_searched = nodes_searched + 1

    if check_win(board, AI):
        return (WIN_SCORE + depth, None)
    if check_win(board, HUMAN):
        return (-WIN_SCORE - depth, None)

    valid_moves = get_valid_moves(board)
    if len(valid_moves) == 0:
        return (0, None)
    if depth == 0:
        return (evaluate(board, AI), None)

    moves = order_moves(valid_moves)
    best_col = moves[0]

    if maximizing:
        best_score = -10000000
        for col in moves:
            child = drop_disc(board, col, AI)
            score = minimax_no_pruning(child, depth - 1, False)[0]
            if score > best_score:
                best_score = score
                best_col = col
        return (best_score, best_col)
    else:
        best_score = 10000000
        for col in moves:
            child = drop_disc(board, col, HUMAN)
            score = minimax_no_pruning(child, depth - 1, True)[0]
            if score < best_score:
                best_score = score
                best_col = col
        return (best_score, best_col)