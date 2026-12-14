def sarsa_update(q_table: list, state: int, action: int, reward: float, next_state: int, next_action: int, alpha: float, gamma: float) -> list:
    """
    Returns a copied Q-table after one SARSA update.
    """
    new_q_table=[row.copy() for row in q_table]
    current_q=q_table[state][action]
    next_q=q_table[next_state][next_action]

    td_error=reward+gamma*next_q-current_q
    #updated q value
    new_q_table[state][action]=current_q+alpha*td_error
    return new_q_table